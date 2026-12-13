"""STEP 3. CCTV 영상 좌표 ↔ MORAI MGeo 도로 좌표(ENU X/Y, m) Homography.

* 지면(도로면)을 평면으로 보고, 대응점 ≥ 4 개로 정규화 DLT(Hartley) 로 H(image→world) 를 구한다.
* 지면 기준점 = Bounding Box 하단 중앙 (차량·보행자가 도로에 닿는 점).
* 대응점은 rule_based.yaml calibration.image_points / world_points 에 실제 CCTV 화면을 보고 넣는다.
  값이 없으면 `HomographyCalibration.from_config` 가 None 과 경고를 돌려주고, 파이프라인은 검출·추적만 한다.
* 검증: 점 개수, 중복·공선(퇴화) 배치, 각 대응점 재투영 오차(m)와 RMSE, 수평선 넘어가는 점(동차 좌표 w 부호),
  조건수. 기준을 넘으면 `CalibrationError`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


class CalibrationError(ValueError):
    pass


def _normalize(pts: np.ndarray):
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2.0) / max(d, 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    ph = np.c_[pts, np.ones(len(pts))] @ T.T
    return ph[:, :2], T


def estimate_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """정규화 DLT. src, dst: (N,2), N ≥ 4. dst ~ H @ src."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    a, Ta = _normalize(src)
    b, Tb = _normalize(dst)
    rows = []
    for (x, y), (u, v) in zip(a, b):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Tb) @ Hn @ Ta
    return H / H[2, 2]


def apply_homography(H: np.ndarray, pts) -> tuple[np.ndarray, np.ndarray]:
    """(N,2) → (N,2) 와 동차 좌표 w (N,)."""
    p = np.atleast_2d(np.asarray(pts, float))[:, :2]
    q = np.c_[p, np.ones(len(p))] @ H.T
    w = q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = q[:, :2] / w[:, None]
    return out, w


def _min_triangle_area(pts: np.ndarray) -> float:
    """어떤 세 점도 거의 한 직선 위에 있지 않은지 (DLT 퇴화 방지)."""
    n = len(pts)
    best = np.inf
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                a, b, c = pts[i], pts[j], pts[k]
                best = min(best, abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2)
    return float(best)


@dataclass
class HomographyCalibration:
    H: np.ndarray                    # image(px) → world(m)
    H_inv: np.ndarray                # world → image
    image_points: np.ndarray
    world_points: np.ndarray
    errors_m: np.ndarray             # 대응점별 image→world 재투영 오차
    errors_px: np.ndarray            # 대응점별 world→image 재투영 오차
    w_sign: float                    # 대응점에서의 동차 좌표 w 부호 (이 부호가 아니면 수평선 너머)

    # ------------------------------------------------------------------ build
    @classmethod
    def fit(cls, image_points, world_points, max_rmse_m: float = 0.5, max_point_error_m: float = 1.0,
            min_triangle_px2: float = 50.0, min_triangle_m2: float = 0.5) -> "HomographyCalibration":
        ip = np.asarray(image_points, float).reshape(-1, 2)
        wp = np.asarray(world_points, float)
        wp = wp.reshape(len(wp), -1)[:, :2] if wp.size else wp.reshape(0, 2)
        if len(ip) != len(wp):
            raise CalibrationError(f"image_points({len(ip)}) 와 world_points({len(wp)}) 개수가 다르다")
        if len(ip) < 4:
            raise CalibrationError(f"대응점이 {len(ip)}개 — 최소 4개 필요")
        if not (np.isfinite(ip).all() and np.isfinite(wp).all()):
            raise CalibrationError("대응점에 NaN/inf 가 있다")
        if _min_triangle_area(ip) < min_triangle_px2 or _min_triangle_area(wp) < min_triangle_m2:
            raise CalibrationError("대응점 중 세 점이 거의 한 직선 위에 있거나 겹친다 — 화면 전체에 고르게 퍼진 점을 고를 것")
        H = estimate_homography(ip, wp)
        if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
            raise CalibrationError("Homography 가 퇴화했다")
        H_inv = np.linalg.inv(H)
        H_inv /= H_inv[2, 2]
        pred_w, w = apply_homography(H, ip)
        if not (np.all(w > 0) or np.all(w < 0)):
            raise CalibrationError("대응점 일부가 수평선 반대편으로 투영된다 — 지면 위 점인지 확인할 것")
        pred_i, _ = apply_homography(H_inv, wp)
        err_m = np.linalg.norm(pred_w - wp, axis=1)
        err_px = np.linalg.norm(pred_i - ip, axis=1)
        cal = cls(H, H_inv, ip, wp, err_m, err_px, float(np.sign(w[0])))
        rmse = cal.rmse_m
        if rmse > max_rmse_m or err_m.max() > max_point_error_m:
            worst = int(np.argmax(err_m))
            raise CalibrationError(
                f"보정 오차 과다: RMSE {rmse:.3f} m (허용 {max_rmse_m}), 최대 {err_m.max():.3f} m @ 점 {worst} "
                f"(허용 {max_point_error_m}) — 대응점 입력 오류나 지면이 아닌 점을 확인할 것")
        return cal

    @classmethod
    def from_config(cls, cfg: dict | None) -> tuple["HomographyCalibration | None", list[str]]:
        """설정에서 만든다. 대응점이 비어 있으면 (None, [경고]) — 임의 값으로 채우지 않는다."""
        cfg = cfg or {}
        ip, wp = cfg.get("image_points") or [], cfg.get("world_points") or []
        warns = []
        pf = cfg.get("points_file")
        if pf and not ip and not wp:
            from .points_file import PointsFile
            if Path(pf).exists():   # 아직 안 만들었으면 아래 '대응점 없음' 경고 하나로 충분하다
                pts = PointsFile.load(pf)
                ip, wp, _ = pts.pairs()
                miss = pts.missing_world()
                if miss:
                    warns.append(f"보정 점 {len(miss)}개는 지도 좌표(world)가 비어 있어 제외: {', '.join(miss)}")
                if 0 < len(ip) < 4:
                    return None, warns + [f"지도 좌표가 있는 보정 점이 {len(ip)}개뿐 — 최소 4개(권장 6개 이상) 필요. "
                                          "검출·추적만 수행한다."]
        elif pf:
            warns.append("calibration.image_points/world_points 가 있어 points_file 은 무시한다")
        if not ip and not wp:
            return None, warns + ["카메라 보정 대응점(calibration.image_points/world_points 또는 points_file)이 없다 — "
                                  "실제 거리·속도가 필요한 규칙(신호위반/속도위반/무단횡단/우회전 위반)은 비활성화하고 "
                                  "검출·추적만 수행한다."]
        cal = cls.fit(ip, wp, float(cfg.get("max_rmse_m", 0.5)), float(cfg.get("max_point_error_m", 1.0)))
        if len(cal.image_points) == 4:
            warns.append("대응점 4개는 Homography 를 정확히 결정하므로 재투영 오차가 항상 0 이다(검증 불가) — 6개 이상 권장")
        return cal, warns

    # ------------------------------------------------------------------ use
    @property
    def rmse_m(self) -> float:
        return float(np.sqrt(np.mean(self.errors_m ** 2)))

    def image_to_world(self, pts) -> np.ndarray:
        """(N,2) 픽셀 → (N,2) ENU m. 수평선 너머(w 부호 반대)·무한대 점은 NaN."""
        out, w = apply_homography(self.H, pts)
        bad = (np.sign(w) != self.w_sign) | (np.abs(w) < 1e-9)
        out[bad] = np.nan
        return out

    def world_to_image(self, pts) -> np.ndarray:
        """(N,2) ENU m → (N,2) 픽셀. 카메라 뒤쪽 점은 NaN (그리기용)."""
        out, w = apply_homography(self.H_inv, pts)
        # world→image 의 w 부호가 대응점과 다르면 그 점은 화면에 보이지 않는 쪽이다.
        ref = np.sign(apply_homography(self.H_inv, self.world_points[:1])[1][0])
        bad = (np.sign(w) != ref) | (np.abs(w) < 1e-9)
        out[bad] = np.nan
        return out

    def report(self) -> dict:
        return {"n_points": int(len(self.image_points)), "rmse_m": round(self.rmse_m, 4),
                "max_error_m": round(float(self.errors_m.max()), 4),
                "rmse_px": round(float(np.sqrt(np.mean(self.errors_px ** 2))), 3),
                "point_errors_m": [round(float(e), 4) for e in self.errors_m],
                "condition_number": float(np.linalg.cond(self.H)),
                "H_image_to_world": self.H.tolist()}


def ground_point(bbox) -> np.ndarray:
    """Bounding Box 하단 중앙 = 객체가 지면에 닿는 기준점 (픽셀)."""
    x1, y1, x2, y2 = np.asarray(bbox, float)[:4]
    return np.array([(x1 + x2) / 2.0, y2])
