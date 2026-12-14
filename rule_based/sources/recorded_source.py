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

    def __init__(self, rec_dir: str | Path, cam: int, max_frames: int | None = None,
                 start_t: float | None = None, time_scale: float = 1.0):
        """start_t: 녹화 t 가 이보다 앞선 프레임은 건너뛴다 (프레임 번호는 녹화 번호 그대로).
        time_scale: 내보내는 시각 = 녹화 t × time_scale. MORAI 가 실시간보다 느리게 돌면(시뮬레이션 1 s 가
        PC 1/time_scale s) PC 시각으로 잰 속도가 그만큼 낮게 나오므로 시뮬레이션 시각으로 바꿔 준다."""
        import cv2
        self._cv2 = cv2
        self.dir, self.cam, self.max_frames = Path(rec_dir), int(cam), max_frames
        self.start_t, self.time_scale = start_t, float(time_scale)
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
        self._fps /= self.time_scale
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
        for i, r in enumerate(self.rows):
            if self.max_frames is not None and n >= self.max_frames:
                return
            if self.start_t is not None and float(r["t"]) < self.start_t:
                continue                                    # 시나리오 시작 전 (차량이 스폰 자리에 멈춰 있음)
            img = self._load(r)
            if img is None:
                self.missing += 1
                continue
            yield Frame(int(r.get("i", i)), float(r["t"]) * self.time_scale, img)
            n += 1

    def describe(self) -> dict:
        d = super().describe()
        d.update({"source": f"recording://{self.dir}#cam{self.cam}", "camera": self.cam, "n_frames": len(self.rows),
                  "missing": self.missing, "start_t": self.start_t, "time_scale": self.time_scale,
                  "time_base": ("recording t (PC clock, relative to first frame)" if self.time_scale == 1.0
                                else f"recording t × {self.time_scale:.4f} (simulation seconds)"),
                  "time_origin_wall_s": self.meta.get("t0_wall_s")})
        return d
