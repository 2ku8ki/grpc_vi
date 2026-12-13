"""STEP 1. 객체 검출 (vehicle / pedestrian).

YOLO 는 *검출만* 한다. 위반 판단은 하지 않는다.

- `YoloDetector`: 학습된 YOLO26(N/S/M...) 가중치를 ultralytics 로 불러와 프레임별 Bounding Box 를 낸다.
  모델 크기는 가중치 파일만 바꾸면 된다 (코드는 model.names 로 클래스를 읽으므로 모델별 수정이 없다).
  가중치가 없으면 다운로드·학습하지 않고 `DetectorUnavailable` 을 낸다.
- `ReplayDetector`: 미리 저장한 검출 결과(JSON)를 프레임 번호로 재생한다 — 가중치 없이 추적/규칙을 검증할 때 쓴다.
"""
from __future__ import annotations

import json
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TARGET_CLASSES = ("vehicle", "pedestrian")


class DetectorUnavailable(RuntimeError):
    pass


@dataclass
class Detection:
    bbox: np.ndarray                 # [x1, y1, x2, y2] 픽셀
    score: float
    class_name: str                  # "vehicle" | "pedestrian"
    source_class: str | int | None = None   # 모델 원래 클래스 (이름 또는 ID)
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self.bbox = np.asarray(self.bbox, dtype=float).reshape(4)
        self.score = float(self.score)

    def to_dict(self) -> dict:
        return {"bbox": [round(float(v), 2) for v in self.bbox], "score": round(self.score, 4),
                "class_name": self.class_name, "source_class": self.source_class}


class BaseDetector(ABC):
    @abstractmethod
    def detect(self, image: np.ndarray, frame_index: int | None = None) -> list[Detection]:
        ...

    def describe(self) -> dict:
        return {"type": type(self).__name__}


def resolve_device(device: str | int | None) -> str:
    """'auto' → CUDA 가 보이면 'cuda:0', 아니면 'cpu'. torch 가 없으면 'cpu'."""
    if device not in (None, "auto"):
        return str(device)
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def build_class_lookup(model_names: dict, class_map: dict) -> tuple[dict, list]:
    """model.names({id: name}) 와 설정 class_map({target: [name 또는 id, ...]}) → ({model_id: target}, 미매핑 이름).

    이름 비교는 대소문자 무시. 설정에 있지만 모델에 없는 이름은 무시하고, 모델에 있지만 매핑되지 않은 클래스는
    검출에서 제외된다(두 번째 반환값으로 알려 준다)."""
    by_name = {str(n).lower(): int(i) for i, n in model_names.items()}
    lookup: dict[int, str] = {}
    for target, keys in (class_map or {}).items():
        if target not in TARGET_CLASSES:
            raise ValueError(f"class_map 대상은 {TARGET_CLASSES} 중 하나여야 한다: {target!r}")
        for k in keys or []:
            mid = int(k) if isinstance(k, int) or (isinstance(k, str) and k.isdigit()) else by_name.get(str(k).lower())
            if mid is None or mid not in model_names:
                continue
            if mid in lookup and lookup[mid] != target:
                raise ValueError(f"모델 클래스 {mid}({model_names[mid]}) 가 {lookup[mid]} 와 {target} 에 동시에 매핑됨")
            lookup[mid] = target
    unmapped = [str(n) for i, n in model_names.items() if int(i) not in lookup]
    return lookup, unmapped


class YoloDetector(BaseDetector):
    def __init__(self, weights: str | Path | None, class_map: dict, conf: float = 0.1, iou: float = 0.7,
                 imgsz: int | None = 640, device: str | None = "auto", half: bool | str = "auto",
                 max_det: int = 300):
        if not weights:
            raise DetectorUnavailable(
                "YOLO 가중치가 설정되지 않았다 (rule_based.yaml detector.weights 또는 --weights). "
                "학습된 YOLO26 가중치(.pt) 경로를 지정하거나, 검출 결과 JSON 을 --detections 로 재생할 것.")
        self.weights = Path(weights)
        try:
            from ultralytics import YOLO
            from ultralytics.utils.downloads import GITHUB_ASSETS_NAMES
        except ImportError as exc:
            raise DetectorUnavailable("ultralytics 가 설치되지 않았다: pip install -r requirements-vision.txt") from exc
        self.pretrained_download = False
        if not self.weights.is_file():
            # 공식 사전학습 가중치 이름(yolo26s.pt 등)만 ultralytics 가 GitHub 릴리스에서 이 경로로 내려받는다.
            # 그 외 경로(학습 결과 best.pt 등)가 없으면 만들어 내지 않고 중단한다.
            if self.weights.name not in GITHUB_ASSETS_NAMES:
                raise DetectorUnavailable(f"YOLO 가중치 파일이 없다: {self.weights} (공식 사전학습 이름이 아니면 다운로드하지 않는다)")
            self.weights.parent.mkdir(parents=True, exist_ok=True)
            self.pretrained_download = True
        self.model = YOLO(str(self.weights))
        names = self.model.names if isinstance(self.model.names, dict) else dict(enumerate(self.model.names))
        self.model_names = {int(k): str(v) for k, v in names.items()}
        self.lookup, unmapped = build_class_lookup(self.model_names, class_map)
        if not self.lookup:
            raise DetectorUnavailable(
                f"class_map 이 모델 클래스와 하나도 맞지 않는다. 모델 클래스: {self.model_names}")
        if unmapped:
            warnings.warn(f"검출에서 제외되는 모델 클래스: {unmapped}")
        self.device = resolve_device(device)
        self.half = (self.device.startswith("cuda")) if half == "auto" else bool(half)
        self.conf, self.iou, self.imgsz, self.max_det = float(conf), float(iou), imgsz, int(max_det)
        # ultralytics 8.4.x 후반부터 half 는 deprecated → quantize=16. 옛 버전은 half 를 그대로 쓴다.
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if "quantize" in DEFAULT_CFG_DICT:
            self._precision_kw = {"quantize": 16} if self.half else {}
        else:
            self._precision_kw = {"half": self.half}

    def detect(self, image: np.ndarray, frame_index: int | None = None) -> list[Detection]:
        res = self.model.predict(image, conf=self.conf, iou=self.iou, imgsz=self.imgsz, device=self.device,
                                 classes=sorted(self.lookup), max_det=self.max_det, verbose=False,
                                 **self._precision_kw)[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        out = []
        for b, s, c in zip(xyxy, conf, cls):
            target = self.lookup.get(int(c))
            if target is not None:
                out.append(Detection(b, float(s), target, self.model_names.get(int(c), int(c))))
        return out

    def describe(self) -> dict:
        return {"type": "YoloDetector", "weights": str(self.weights), "pretrained_download": self.pretrained_download,
                "device": self.device, "half": self.half,
                "conf": self.conf, "iou": self.iou, "imgsz": self.imgsz, "model_classes": self.model_names,
                "class_lookup": {self.model_names[k]: v for k, v in self.lookup.items()}}


class ReplayDetector(BaseDetector):
    """검출 결과 JSON 재생.

    형식: {"frames": [{"frame_index": 0, "detections": [{"bbox": [x1,y1,x2,y2], "score": 0.9,
                                                         "class_name": "vehicle"}, ...]}, ...]}
    `tracks.jsonl` 처럼 프레임마다 한 줄인 JSON Lines({"frame_index", "detections"}) 도 읽는다."""

    def __init__(self, frames: dict[int, list[Detection]], path: str | None = None):
        self.frames = frames
        self.path = path

    @classmethod
    def from_file(cls, path: str | Path) -> "ReplayDetector":
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix == ".jsonl":
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            data = json.loads(text)
            rows = data["frames"] if isinstance(data, dict) else data
        frames: dict[int, list[Detection]] = {}
        for r in rows:
            dets = []
            for d in r.get("detections", []):
                if d["class_name"] not in TARGET_CLASSES:
                    raise ValueError(f"{p}: 알 수 없는 class_name {d['class_name']!r}")
                dets.append(Detection(d["bbox"], d.get("score", 1.0), d["class_name"], d.get("source_class")))
            frames[int(r["frame_index"])] = dets
        return cls(frames, str(p))

    def detect(self, image: np.ndarray | None, frame_index: int | None = None) -> list[Detection]:
        return list(self.frames.get(int(frame_index), [])) if frame_index is not None else []

    def describe(self) -> dict:
        return {"type": "ReplayDetector", "path": self.path, "frames": len(self.frames)}
