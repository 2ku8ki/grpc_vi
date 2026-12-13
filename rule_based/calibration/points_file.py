"""카메라 보정 대응점 파일 (YAML).

화면 점은 `pick_points` 도구로 클릭해서 채우고, 지도 좌표(ENU X/Y, m)는 사람이 실제 값을 확인해 넣는다.
지도 좌표가 비어 있는(null) 점은 보정에 쓰지 않는다 — 임의 값으로 채우지 않는다.

    image_size: [640, 480]
    points:
      - name: P1
        image: [312.0, 355.0]      # 픽셀 (u, v)
        world: [123.45, -67.89]    # MGeo ENU (x, y) m — 모르면 null
        note: 북쪽 정지선 왼쪽 끝
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class CalibPoint:
    name: str
    image: list[float]
    world: list[float] | None = None
    note: str = ""

    def to_dict(self) -> dict:
        return {"name": self.name, "image": [round(float(v), 1) for v in self.image],
                "world": None if self.world is None else [float(v) for v in self.world[:2]], "note": self.note}


@dataclass
class PointsFile:
    points: list[CalibPoint] = field(default_factory=list)
    image_size: list[int] | None = None

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: str | Path) -> "PointsFile":
        p = Path(path)
        if not p.exists():
            return cls()
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        pts = []
        for i, d in enumerate(raw.get("points") or []):
            img = d.get("image")
            if img is None or len(img) < 2:
                raise ValueError(f"{p}: points[{i}] 에 image [u, v] 가 없다")
            w = d.get("world")
            if w is not None and (len(w) < 2 or any(v is None for v in w[:2])):
                w = None
            pts.append(CalibPoint(str(d.get("name") or f"P{i + 1}"), [float(v) for v in img[:2]],
                                  None if w is None else [float(v) for v in w[:2]], str(d.get("note") or "")))
        return cls(pts, raw.get("image_size"))

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        body = yaml.safe_dump({"image_size": self.image_size, "points": [q.to_dict() for q in self.points]},
                              allow_unicode=True, sort_keys=False, default_flow_style=None)
        p.write_text("# 카메라 보정 대응점 — image 는 pick_points 로 클릭, world 는 MGeo ENU(x, y) m 실제 값 (모르면 null)\n"
                     + body, encoding="utf-8")

    # ------------------------------------------------------------------ edit
    def next_name(self) -> str:
        used = {q.name for q in self.points}
        i = 1
        while f"P{i}" in used:
            i += 1
        return f"P{i}"

    def add(self, u: float, v: float) -> CalibPoint:
        q = CalibPoint(self.next_name(), [float(u), float(v)])
        self.points.append(q)
        return q

    def nearest(self, u: float, v: float, max_px: float = 15.0) -> int | None:
        best, idx = max_px, None
        for i, q in enumerate(self.points):
            d = ((q.image[0] - u) ** 2 + (q.image[1] - v) ** 2) ** 0.5
            if d <= best:
                best, idx = d, i
        return idx

    # ------------------------------------------------------------------ use
    def pairs(self) -> tuple[list[list[float]], list[list[float]], list[str]]:
        """지도 좌표가 있는 점만 (image_points, world_points, names)."""
        done = [q for q in self.points if q.world is not None]
        return [q.image for q in done], [q.world for q in done], [q.name for q in done]

    def missing_world(self) -> list[str]:
        return [q.name for q in self.points if q.world is None]
