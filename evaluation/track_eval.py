"""rule_based 추적 결과 ↔ MORAI GT 채점 (지도 좌표 기준).

필요한 것
  * rule_based 출력 폴더 (tracks.jsonl, summary.json) — 카메라 보정이 된 상태로 돌린 것 (track 의 world_position 필요)
  * `evaluation.morai_gt_recorder` 로 같은 시간대에 기록한 gt.jsonl
  * 보정 점의 world 좌표는 MORAI 액터 좌표와 같은 좌표계여야 한다 (MORAI 화면/액터에서 읽은 x, y)

    python -m evaluation.track_eval --run outputs/rule_based/live_morai_grpc --gt outputs/eval/gt.jsonl

채점 방법
  * 시간 맞추기: 프레임 시각(첫 프레임 기준 상대 시각) + summary 의 source.time_origin_s = 서버 시각 → GT 를 선형 보간
  * 짝짓기: 같은 클래스끼리, 거리 = max(0, |추적 지면점 − GT 중심| − GT 반지름(√(ex²+ey²))) 로 헝가리안, 문턱 gate_m
    (추적 지면점은 박스 아래 중앙 = 차의 앞/뒤 끝이라 중심과 반 길이만큼 떨어지는 게 정상이라 반지름을 뺀다)
  * 화면 안 GT 만 '찾아야 할 대상' : GT 중심을 보정(Homography 역변환)으로 화면에 투영해 화면 안이면 대상.
    가려짐은 모른다 — 가려진 GT 도 놓침(FN)으로 센다.
  * obstacle 타입은 기본으로 '무시 영역' : 그것과 짝지어진 추적은 오검출로 안 세고, 못 찾아도 놓침으로 안 센다.
  * 지표: TP / FP / FN / ID 전환(IDSW) / MOTA = 1 − (FN+FP+IDSW)/GT, 재현율, 정밀도, 위치 오차, 속도 오차
    (GT 속도는 GT 위치 변화로 계산 — velocity 필드의 단위·좌표계를 가정하지 않는다)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------- GT
class GtTimeline:
    """gt.jsonl → 액터별 시계열. at(t) 로 그 시각 위치를 보간한다."""

    def __init__(self, records: list[dict], max_gap_s: float = 0.5):
        self.max_gap_s = float(max_gap_s)
        series: dict[str, list] = defaultdict(list)
        self.info: dict[str, dict] = {}
        for r in sorted(records, key=lambda r: r["t_s"]):
            for a in r["actors"]:
                series[a["id"]].append((float(r["t_s"]), float(a["center"][0]), float(a["center"][1])))
                self.info[a["id"]] = {"type": a["type"], "extent": a["extent"]}
        self.series = {k: np.asarray(v, float) for k, v in series.items()}
        ts = [float(r["t_s"]) for r in records]
        self.t_range = (min(ts), max(ts)) if ts else (np.nan, np.nan)

    @classmethod
    def load(cls, path: str | Path, **kw) -> "GtTimeline":
        recs = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not recs:
            raise ValueError(f"GT 기록이 비어 있다: {path}")
        return cls(recs, **kw)

    def at(self, t: float, speed_window_s: float = 0.5) -> list[dict]:
        out = []
        for aid, s in self.series.items():
            ts = s[:, 0]
            i = int(np.searchsorted(ts, t))
            if i == 0 or i == len(ts):
                near = ts[0] if i == 0 else ts[-1]
                if abs(near - t) > self.max_gap_s:
                    continue
                xy = s[0, 1:] if i == 0 else s[-1, 1:]
            else:
                t0, t1 = ts[i - 1], ts[i]
                if t1 - t0 > self.max_gap_s:
                    continue
                a = (t - t0) / max(t1 - t0, 1e-9)
                xy = s[i - 1, 1:] * (1 - a) + s[i, 1:] * a
            ext = self.info[aid]["extent"]
            out.append({"id": aid, "type": self.info[aid]["type"], "xy": xy,
                        "radius": float(np.hypot(ext[0], ext[1])), "speed_kph": self._speed(s, t, speed_window_s)})
        return out

    @staticmethod
    def _speed(s: np.ndarray, t: float, w: float) -> float | None:
        m = np.abs(s[:, 0] - t) <= w / 2
        if m.sum() < 2:
            return None
        q = s[m]
        dt = q[-1, 0] - q[0, 0]
        if dt <= 1e-6:
            return None
        return float(np.linalg.norm(q[-1, 1:] - q[0, 1:]) / dt * 3.6)


# ---------------------------------------------------------------------------- 결과
@dataclass
class ClassStats:
    gt: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    idsw: int = 0
    pos_err: list = field(default_factory=list)
    speed_err: list = field(default_factory=list)

    def to_dict(self) -> dict:
        def m(v):
            return None if not v else round(float(np.mean(v)), 3)
        return {"gt": self.gt, "tp": self.tp, "fp": self.fp, "fn": self.fn, "idsw": self.idsw,
                "mota": None if self.gt == 0 else round(1 - (self.fn + self.fp + self.idsw) / self.gt, 4),
                "recall": None if self.gt == 0 else round(self.tp / self.gt, 4),
                "precision": None if self.tp + self.fp == 0 else round(self.tp / (self.tp + self.fp), 4),
                "mean_center_dist_m": m(self.pos_err), "mean_abs_speed_err_kph": m(self.speed_err),
                "n_speed_samples": len(self.speed_err)}


def evaluate(frames: list[dict], gt: GtTimeline, time_origin_s: float, calibration=None,
             image_size: tuple[int, int] | None = None, gate_m: float = 2.0, obstacle_as: str = "ignore",
             exclude_ids=("Ego",), image_margin_px: int = 0) -> dict:
    """frames: tracks.jsonl 한 줄씩(dict). calibration: HomographyCalibration (화면 안 판정용, 없으면 GT 전부 대상)."""
    classes = ("vehicle", "pedestrian")
    stats = {c: ClassStats() for c in classes}
    last_match: dict[str, int] = {}                 # GT id → 마지막으로 짝지어진 track id
    per_gt: dict[str, dict] = defaultdict(lambda: {"visible_frames": 0, "matched_frames": 0, "track_ids": set()})
    n_frames_used = 0
    for fr in frames:
        tracks = [t for t in fr.get("tracks", []) if t.get("world_position") is not None]
        if fr.get("tracks") and not tracks:
            raise ValueError("track 에 world_position 이 없다 — 카메라 보정 후 다시 돌린 결과로 평가할 것")
        t_abs = time_origin_s + float(fr["timestamp"])
        if not (gt.t_range[0] - gt.max_gap_s <= t_abs <= gt.t_range[1] + gt.max_gap_s):
            continue
        n_frames_used += 1
        gts = [g for g in gt.at(t_abs) if g["id"] not in set(exclude_ids)]
        for g in gts:
            if g["type"] == "obstacle":
                g["class"], g["ignore"] = ("vehicle", False) if obstacle_as == "vehicle" else ("vehicle", True)
            else:
                g["class"], g["ignore"] = g["type"], g["type"] not in classes
            g["visible"] = _visible(g["xy"], calibration, image_size, image_margin_px)
        for c in classes:
            T = [t for t in tracks if t["class_name"] == c]
            G = [g for g in gts if g["class"] == c]
            matched_t, matched_g = set(), set()
            if T and G:
                cost = np.array([[max(0.0, float(np.linalg.norm(np.asarray(t["world_position"]) - g["xy"])) - g["radius"])
                                  for g in G] for t in T])
                r, k = linear_sum_assignment(cost)
                for i, j in zip(r, k):
                    if cost[i, j] <= gate_m:
                        matched_t.add(i), matched_g.add(j)
                        g, t = G[j], T[i]
                        if g["ignore"]:
                            continue
                        if not g["visible"]:          # 화면 밖으로 투영되지만 맞게 추적됨 → 대상에 포함
                            g["visible"] = True
                        st = stats[c]
                        st.tp += 1
                        st.pos_err.append(float(np.linalg.norm(np.asarray(t["world_position"]) - g["xy"])))
                        if t.get("speed_kph") is not None and g["speed_kph"] is not None:
                            st.speed_err.append(abs(float(t["speed_kph"]) - g["speed_kph"]))
                        prev = last_match.get(g["id"])
                        if prev is not None and prev != t["track_id"]:
                            st.idsw += 1
                        last_match[g["id"]] = t["track_id"]
                        per_gt[g["id"]]["matched_frames"] += 1
                        per_gt[g["id"]]["track_ids"].add(t["track_id"])
            st = stats[c]
            st.fp += sum(1 for i in range(len(T)) if i not in matched_t)
            for j, g in enumerate(G):
                if g["ignore"] or not g["visible"]:
                    continue
                st.gt += 1
                per_gt[g["id"]]["visible_frames"] += 1
                if j not in matched_g:
                    st.fn += 1
    return {"frames_evaluated": n_frames_used, "frames_total": len(frames), "gate_m": gate_m,
            "obstacle_as": obstacle_as, "excluded_ids": list(exclude_ids),
            "visibility": "calibration_projection" if calibration is not None else "all_gt",
            "classes": {c: s.to_dict() for c, s in stats.items()},
            "per_gt": {k: {"type": gt.info[k]["type"], "visible_frames": v["visible_frames"],
                           "matched_frames": v["matched_frames"], "track_ids": sorted(v["track_ids"])}
                       for k, v in sorted(per_gt.items())}}


def _visible(xy, cal, size, margin) -> bool:
    if cal is None or size is None:
        return True
    p = cal.world_to_image(np.asarray(xy, float)[None])[0]
    if not np.isfinite(p).all():
        return False
    w, h = size
    return -margin <= p[0] < w + margin and -margin <= p[1] < h + margin


# ---------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    from rule_based.adapters.scenario_context import resolve
    from rule_based.calibration.homography import HomographyCalibration
    ap = argparse.ArgumentParser(prog="evaluation.track_eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="rule_based 출력 폴더 (tracks.jsonl, summary.json)")
    ap.add_argument("--gt", required=True, help="evaluation.morai_gt_recorder 가 만든 gt.jsonl")
    ap.add_argument("--gate", type=float, default=2.0, help="짝짓기 거리 문턱 m (GT 반지름 뺀 뒤)")
    ap.add_argument("--obstacle-as", choices=["ignore", "vehicle"], default="ignore")
    ap.add_argument("--exclude", nargs="*", default=["Ego"], help="평가에서 뺄 GT id (카메라를 단 Ego 등)")
    ap.add_argument("--time-origin", type=float, help="첫 프레임의 서버 시각(s) — 기본: summary.json 에서")
    a = ap.parse_args(argv)

    run = resolve(a.run)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    src = (summary.get("run") or {}).get("source") or {}
    origin = a.time_origin if a.time_origin is not None else src.get("time_origin_s")
    if origin is None:
        print("summary.json 에 source.time_origin_s 가 없다 (morai-grpc 입력이 아님?) — --time-origin 으로 줄 것",
              file=sys.stderr)
        return 2
    cal = None
    if summary.get("calibration"):
        ccfg = dict((summary.get("config") or {}).get("calibration") or {})
        if ccfg.get("points_file"):
            ccfg["points_file"] = str(resolve(ccfg["points_file"]))
        cal, _ = HomographyCalibration.from_config(ccfg)
    size = tuple(src["size"]) if src.get("size") else None
    frames = [json.loads(ln) for ln in (run / "tracks.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    res = evaluate(frames, GtTimeline.load(resolve(a.gt)), float(origin), cal, size, a.gate, a.obstacle_as, a.exclude)
    (run / "eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval] 프레임 {res['frames_evaluated']}/{res['frames_total']} 평가 (화면 판정: {res['visibility']})")
    for c, s in res["classes"].items():
        print(f"[eval] {c:10s} GT {s['gt']:5d}  TP {s['tp']:5d}  FP {s['fp']:4d}  FN {s['fn']:4d}  IDSW {s['idsw']:3d}  "
              f"MOTA {s['mota']}  recall {s['recall']}  precision {s['precision']}  "
              f"중심거리 {s['mean_center_dist_m']} m  속도오차 {s['mean_abs_speed_err_kph']} km/h")
    for gid, v in res["per_gt"].items():
        print(f"[eval]   GT {gid} ({v['type']}): 화면 안 {v['visible_frames']} / 맞춤 {v['matched_frames']} 프레임, "
              f"track id {v['track_ids']}")
    print(f"[eval] 저장: {run / 'eval.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
