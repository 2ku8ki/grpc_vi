"""프레임 입력 인터페이스. 파이프라인은 이 인터페이스만 본다 (동영상 파일 / 카메라 스트림 / MORAI 카메라 교체 가능)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass
class Frame:
    index: int                 # 0 부터
    timestamp: float           # 초. 파일은 index / fps (+offset), 실시간 소스는 수신 시각
    image: np.ndarray | None   # BGR (H, W, 3)


class FrameSource(ABC):
    #: True 면 프레임 시각이 '지금'이다 (MORAI 신호를 실시간으로 읽어 같은 시각에 맞출 수 있다).
    is_live: bool = False

    @property
    @abstractmethod
    def fps(self) -> float:
        ...

    @property
    @abstractmethod
    def size(self) -> tuple[int, int]:
        """(width, height)"""

    @abstractmethod
    def __iter__(self) -> Iterator[Frame]:
        ...

    def close(self):
        pass

    def describe(self) -> dict:
        return {"type": type(self).__name__, "fps": self.fps, "size": list(self.size), "is_live": self.is_live}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
