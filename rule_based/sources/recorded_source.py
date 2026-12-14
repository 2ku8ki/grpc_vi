"""evaluation.morai_cam_recorder 녹화를 *녹화 당시 프레임 시각 그대로* 재생하는 FrameSource.

동영상 파일(VideoSource)은 시각을 index / fps 로 만들지만, MORAI 녹화는 프레임 간격이 일정하지 않으므로
frames.jsonl 의 t 를 그대로 쓴다. 같은 녹화의 signals.json 을 signal.provider=log 로 주면 신호 시각도 맞는다.

    python -m rule_based.main --source rec:<녹화 폴더>:<카메라 번호> --signal-log <녹화 폴더>/signals.json
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np

from .frame_source import Frame, FrameSource


class RecordedFrameSource(FrameSource):
    is_live = False

    def __init__(self, rec_dir: str | Path, cam: int, max_frames: int | None = None):
        import cv2
        self._cv2 = cv2
        self.dir, self.cam, self.max_frames = Path(rec_dir), int(cam), max_frames
        self.rows = [json.loads(l) for l in open(self.dir / "frames.jsonl", encoding="utf-8")]
        self.rows = [r for r in self.rows if r["files"].get(str(self.cam))]
        if not self.rows:
            raise FileNotFoundError(f"녹화 {self.dir} 에 카메라 {self.cam} 프레임이 없다")
        self.meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        first = self._load(self.rows[0])
        self._size = (int(first.shape[1]), int(first.shape[0]))
        ts = [r["t"] for r in self.rows]
        dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 0.0
        self._fps = 1.0 / dt if dt > 0 else float(self.meta.get("fps") or 6.0)
        self.missing = 0

    def _load(self, row):
        p = self.dir / row["files"][str(self.cam)]
        return self._cv2.imdecode(np.fromfile(str(p), np.uint8), self._cv2.IMREAD_COLOR)

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    def __iter__(self) -> Iterator[Frame]:
        n = 0
        for r in self.rows:
            if self.max_frames is not None and n >= self.max_frames:
                return
            img = self._load(r)
            if img is None:
                self.missing += 1
                continue
            yield Frame(n, float(r["t"]), img)
            n += 1

    def describe(self) -> dict:
        d = super().describe()
        d.update({"source": f"recording://{self.dir}#cam{self.cam}", "camera": self.cam, "n_frames": len(self.rows),
                  "missing": self.missing, "time_base": "recording t (PC clock, relative to first frame)",
                  "time_origin_wall_s": self.meta.get("t0_wall_s")})
        return d
