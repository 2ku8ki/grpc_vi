"""CCTV 카메라 배치(센서셋)와 가시성 라벨.

카메라는 모두 Ego 에 붙어 있고 Ego 는 고정 위치(live.ego.fixed_pose)에 서 있다. 센서셋 JSON 의 pos/rot 은 Ego 기준
상대값이므로 월드 pose 는 Ego pose 와 합성해서 얻는다.

규약 (config `live.ego.camera_rig`)
  - yaw: 월드 yaw = Ego yaw + yaw_sign * 카메라 yaw.  yaw_sign=+1 은 카메라 3 화면에서 30 km/h 표지가 예측 위치에 보이는 것으로
    확정(2026-12-13).
  - pitch: 양수 = 아래를 봄 (카메라 2~5 가 pitch 20~35 으로 도로를 내려다보는 배치와 일치).
  - pos: x = Ego 전방, y = Ego 좌측 * y_sign. y_sign=+1 은 카메라 4 화면에서 W 횡단보도 중심의 투영 픽셀로 확정(2026-12-13).
    `y_sign_confirmed: false` 로 두면 반대 부호로도 계산해 결과가 달라지는 이벤트를 `y_ambiguous` 로 표시한다.
  - 카메라: 핀홀, cameraFOV 는 가로 화각, 해상도 cameraResWidth x cameraResHeight, 거리 maxDepthRange 이내.

한계: 가림(차량/건물이 시야를 막는 것)은 모델링하지 않는다. 대상은 차량/보행자 *중심점*이 화면 안에 있는지로 본다.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class CameraRig:
    def __init__(self, ego: dict, cameras: list, yaw_sign: int = 1, y_sign: int = 1, y_sign_confirmed: bool = False,
                 primary=(2, 3, 4, 5), gap_s: float = 1.0):
        self.ego, self.yaw_sign, self.y_sign, self.y_confirmed = ego, int(yaw_sign), int(y_sign), bool(y_sign_confirmed)
        self.cams = {int(c["id"]): c for c in cameras}
        self.primary = [k for k in primary if k in self.cams]
        self.gap_s = float(gap_s)

    # ------------------------------------------------------------------ 생성
    @classmethod
    def from_config(cls, cfg: dict):
        ec = cfg["live"]["ego"]
        rig, fp = ec.get("camera_rig") or {}, ec.get("fixed_pose")
        if not fp or not rig.get("sensor_set"):
            return None                                  # Ego 가 고정이 아니면 카메라 월드 pose 를 알 수 없다
        path = Path(rig["sensor_set"])
        path = path if path.is_absolute() else PROJECT_ROOT / path
        doc = json.loads(path.read_text(encoding="utf-8"))
        cams = []
        for c in doc["cameraList"]:
            cc = c["cc"]
            cams.append({"id": int(c["m_SensorUniqueID"]),
                         "pos": [float(c["pos"][k]) for k in "xyz"],
                         "rot": {k: float(c["rot"][k]) for k in ("roll", "pitch", "yaw")},
                         "fov_h": float(cc["cameraFOV"]), "w": int(cc["cameraResWidth"]), "h": int(cc["cameraResHeight"]),
                         "max_range": float(cc["maxDepthRange"]),
                         "port": int(cc["udpConfig"]["destinationPort"])})
        return cls({k: float(fp[k]) for k in ("x", "y", "z", "yaw_deg")}, cams, rig.get("yaw_sign", 1),
                   rig.get("y_sign", 1), rig.get("y_sign_confirmed", False), rig.get("primary", (2, 3, 4, 5)),
                   rig.get("track_gap_s", 1.0))

    # ------------------------------------------------------------------ 기하
    def pose(self, k: int, y_sign: int | None = None):
        c, e = self.cams[k], self.ego
        ys = self.y_sign if y_sign is None else y_sign
        a = math.radians(e["yaw_deg"])
        fwd, left = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        p = np.array([e["x"], e["y"]]) + fwd * c["pos"][0] + left * (ys * c["pos"][1])
        return np.array([p[0], p[1], e["z"] + c["pos"][2]]), e["yaw_deg"] + self.yaw_sign * c["rot"]["yaw"], c["rot"]["pitch"]

    def project(self, pt3, k: int, y_sign: int | None = None):
        """월드 점 -> (u, v, 깊이 m) 또는 None(화면 밖/뒤/범위 밖). 픽셀 좌표는 좌상단 원점."""
        c = self.cams[k]
        pos, yaw, pitch = self.pose(k, y_sign)
        ya, pi = math.radians(yaw), math.radians(pitch)
        f = np.array([math.cos(pi) * math.cos(ya), math.cos(pi) * math.sin(ya), -math.sin(pi)])
        r = np.array([math.sin(ya), -math.cos(ya), 0.0])
        u = np.cross(r, f)
        d = np.asarray(pt3, float) - pos
        zc = float(d @ f)
        if zc < 0.5 or float(np.linalg.norm(d)) > c["max_range"]:
            return None
        fpx = (c["w"] / 2) / math.tan(math.radians(c["fov_h"] / 2))
        px, py = c["w"] / 2 + fpx * float(d @ r) / zc, c["h"] / 2 - fpx * float(d @ u) / zc
        if not (0 <= px < c["w"] and 0 <= py < c["h"]):
            return None
        return float(px), float(py), zc

    def seen(self, pt3, y_sign: int | None = None) -> dict:
        out = {}
        for k in self.cams:
            q = self.project(pt3, k, y_sign)
            if q is not None:
                out[k] = q
        return out

    def info(self) -> dict:
        return {"yaw_sign": self.yaw_sign, "y_sign": self.y_sign, "y_sign_confirmed": self.y_confirmed,
                "primary": self.primary, "auxiliary": [k for k in self.cams if k not in self.primary],
                "cameras": {k: {"world_pos_xyz": [round(float(v), 2) for v in self.pose(k)[0]],
                                "world_yaw_deg": round(self.pose(k)[1] % 360, 1), "pitch_deg": c["rot"]["pitch"],
                                "fov_h_deg": c["fov_h"], "resolution": [c["w"], c["h"]], "udp_port": c["port"]}
                            for k, c in self.cams.items()}}


# ---------------------------------------------------------------------- 라벨 주석
def _nearest(rows: list, t: float):
    return min(rows, key=lambda r: abs(r["t"] - t)) if rows else None


def _pt(rows_r: dict, z: float):
    return np.array([rows_r["x"], rows_r["y"], z])


def _intervals(times: list, gap_s: float) -> list:
    out = []
    for t in times:
        if out and t - out[-1][1] <= gap_s:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [[round(a, 2), round(b, 2)] for a, b in out]


def annotate(violations: dict, plan: dict, samples: dict, rig: CameraRig) -> dict:
    """violations(label_run 결과)의 events 에 카메라 가시성을 붙이고, 객체별 카메라 구간(`camera_tracks`)을 돌려준다.

    이벤트 필드
      global_id          차량 전역 ID (계획의 vehicle_id; 카메라 간 같은 차량 매칭의 정답)
      cameras            이벤트 시각에 차량 중심점이 화면 안인 카메라 (전체)
      cameras_primary    그중 학습용(primary) 카메라
      cameras_window     이벤트 -2 s ~ +1 s 사이 한 번이라도 보인 카메라 (정지선 접근 등 전후 맥락 판단용)
      judgeable_cameras  이 이벤트를 판단할 수 있는 카메라: 보행자 양보면 차량·보행자가 *동시에* 보이는 카메라, 그 외는 차량이 보이는 카메라
                         (primary 가 있으면 primary 만)
      vehicle_px         judgeable 첫 카메라에서의 차량 중심 픽셀 (u, v) 와 깊이, 차폭 화면 픽셀 수
      y_ambiguous        Y 부호 가정(미확정)을 반대로 바꾸면 보이는 카메라 집합이 달라짐
    """
    zs, width = {}, {}
    for v in plan["vehicles"]:
        zs[v["vehicle_id"]], width[v["vehicle_id"]] = float(v["z"]) + 0.8, float(v["size_lwh_m"][1])
    for k in plan.get("parked", []):
        zs[k["vehicle_id"]], width[k["vehicle_id"]] = float(k["z"]) + 0.8, float(k["size_lwh_m"][1])
    for p in plan["pedestrians"]:
        zs[p["ped_id"]], width[p["ped_id"]] = float(p["start"][2]) + 0.9, 0.5
    alt = -rig.y_sign

    tracks: dict = {}
    for key, rows in samples.items():
        if key not in zs or not rows:
            continue
        per: dict = {}
        cov = 0
        for r in rows:
            s = rig.seen(_pt(r, zs[key]))
            for k in s:
                per.setdefault(k, []).append(r["t"])
            cov += any(k in s for k in rig.primary)
        seq = [k for k, _ in sorted(((k, ts[0]) for k, ts in per.items()), key=lambda kv: kv[1])]
        tracks[key] = {"kind": "ped" if key.startswith("ped") else ("parked" if key.startswith("park") else "vehicle"),
                       "intervals": {int(k): _intervals(ts, rig.gap_s + 1e-6) for k, ts in sorted(per.items())},
                       "first_seen_order": seq, "primary_coverage": round(cov / len(rows), 3), "samples": len(rows)}

    for e in violations.get("events", []):
        vid, t = e.get("vehicle_id") or e["ped_id"], float(e["t_s"])        # 무단횡단은 보행자가 주체
        rows = samples.get(vid, [])
        r0 = _nearest(rows, t)
        e["global_id"] = vid
        if r0 is None or vid not in zs:
            e.update(cameras=[], cameras_primary=[], cameras_window=[], judgeable_cameras=[], y_ambiguous=False)
            continue
        s = rig.seen(_pt(r0, zs[vid]))
        s_alt = rig.seen(_pt(r0, zs[vid]), alt)
        win = sorted({k for r in rows if t - 2.0 <= r["t"] <= t + 1.0 for k in rig.seen(_pt(r, zs[vid]))})
        judge = set(s)
        if e["type"] in ("ped_yield_violation", "ped_waiting_not_yielded") and e.get("ped_id") in samples:
            rp = _nearest(samples[e["ped_id"]], t)
            judge &= set(rig.seen(_pt(rp, zs[e["ped_id"]]))) if rp else set()
        prim = [k for k in sorted(judge) if k in rig.primary]
        judge_l = prim or sorted(judge)
        e.update(cameras=sorted(s), cameras_primary=[k for k in sorted(s) if k in rig.primary], cameras_window=win,
                 judgeable_cameras=judge_l, y_ambiguous=bool(set(s) != set(s_alt)) and not rig.y_confirmed)
        if judge_l:
            u, vv, d = s[judge_l[0]]
            fpx = (rig.cams[judge_l[0]]["w"] / 2) / math.tan(math.radians(rig.cams[judge_l[0]]["fov_h"] / 2))
            e["vehicle_px"] = {"camera": judge_l[0], "u": round(u, 1), "v": round(vv, 1), "depth_m": round(d, 1),
                               "width_px": round(fpx * width[vid] / d, 1)}
    return {"rig": rig.info(), "tracks": tracks}
