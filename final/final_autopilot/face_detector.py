"""Lab8 Haar-cascade 人臉偵測 + solvePnP 距離估計模組（固定使用 Tello 相機內參）。"""

from dataclasses import dataclass
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    from . import config as cfg
except ImportError:
    import config as cfg


@dataclass
class FaceDetection:
    box: Tuple[int, int, int, int]   # (x, y, w, h)
    dist_cm: float
    cx: float
    cy: float
    hits: int


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def estimate_face_distance_cm(
    box: Tuple[int, int, int, int],
    K: np.ndarray,
    D: np.ndarray,
    real_w: float = cfg.FACE_W_CM,
    real_h: float = cfg.FACE_H_CM,
) -> Optional[float]:
    """沿用 lab8.py：以 solvePnP (SOLVEPNP_IPPE) 計算人臉平面到鏡頭距離 (cm)。"""
    x, y, w, h = box
    objp = np.array(
        [
            [-real_w / 2.0, -real_h / 2.0, 0.0],
            [ real_w / 2.0, -real_h / 2.0, 0.0],
            [ real_w / 2.0,  real_h / 2.0, 0.0],
            [-real_w / 2.0,  real_h / 2.0, 0.0],
        ],
        dtype=np.float64,
    )
    imgp = np.array(
        [
            [x, y],
            [x + w, y],
            [x + w, y + h],
            [x, y + h],
        ],
        dtype=np.float64,
    )
    flag = getattr(cv2, "SOLVEPNP_IPPE", cv2.SOLVEPNP_ITERATIVE)
    ok, _rvec, tvec = cv2.solvePnP(objp, imgp, K, D, flags=flag)
    if not ok:
        return None
    dist = float(tvec[2][0])
    if not np.isfinite(dist) or dist <= 0.0:
        return None
    return dist


class FaceDetector:
    """整合 Lab8 Haar 人臉偵測與 IoU + EMA 連續幀確認，降低單幀誤報。"""

    def __init__(
        self,
        K: np.ndarray,
        D: np.ndarray,
        cascade_path: str = cfg.HAAR_CASCADE_XML,
        min_hits: int = cfg.FACE_MIN_HITS,
        ema_alpha: float = cfg.FACE_EMA_ALPHA,
    ):
        if not os.path.exists(cascade_path):
            raise FileNotFoundError(f"找不到 Haar cascade 檔案: {cascade_path}")
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError(f"無法載入 Haar cascade: {cascade_path}")
        self.K = K.astype(np.float64)
        self.D = D.astype(np.float64)
        self.min_hits = min_hits
        self.ema_alpha = ema_alpha
        self.face_scale_k = 1.0
        self._prev: List[Tuple[Tuple[int, int, int, int], float, int]] = []

    def reset(self):
        self._prev = []

    def detect(self, gray_frame: np.ndarray) -> List[FaceDetection]:
        eq = cv2.equalizeHist(gray_frame)
        rects = self.cascade.detectMultiScale(
            eq,
            scaleFactor=cfg.FACE_SCALE_FACTOR,
            minNeighbors=cfg.FACE_MIN_NEIGHBORS,
            minSize=cfg.FACE_MIN_SIZE,
        )
        raw_boxes = [tuple(int(v) for v in r) for r in rects]
        # 由大到小，濾除中心落在已保留大框內的重疊小框（沿用 lab8.py）
        raw_boxes.sort(key=lambda r: r[2] * r[3], reverse=True)
        keep: List[Tuple[int, int, int, int]] = []
        for (x, y, w, h) in raw_boxes:
            cx, cy = x + w / 2.0, y + h / 2.0
            if any(kx < cx < kx + kw and ky < cy < ky + kh for kx, ky, kw, kh in keep):
                continue
            keep.append((x, y, w, h))

        updated: List[Tuple[Tuple[int, int, int, int], float, int]] = []
        for box in keep:
            d = estimate_face_distance_cm(box, self.K, self.D)
            if d is None:
                continue
            d *= self.face_scale_k
            hits = 1
            best_prev = max(self._prev, key=lambda p: _iou(p[0], box), default=None)
            if best_prev is not None and _iou(best_prev[0], box) > 0.30:
                d = self.ema_alpha * d + (1.0 - self.ema_alpha) * best_prev[1]
                hits = best_prev[2] + 1
            updated.append((box, d, hits))

        self._prev = updated
        lo, hi = cfg.FACE_RANGE_CM
        confirmed: List[FaceDetection] = []
        for box, d, hits in updated:
            if hits >= self.min_hits and lo <= d <= hi:
                x, y, w, h = box
                confirmed.append(
                    FaceDetection(
                        box=box,
                        dist_cm=d,
                        cx=x + w / 2.0,
                        cy=y + h / 2.0,
                        hits=hits,
                    )
                )
        confirmed.sort(key=lambda det: det.dist_cm)
        return confirmed

    @staticmethod
    def draw(frame: np.ndarray, detections: List[FaceDetection]) -> None:
        for det in detections:
            x, y, w, h = det.box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label = f"FACE {det.dist_cm:.1f}cm (h={det.hits})"
            org = (x, max(22, y - 8))
            cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2, cv2.LINE_AA)
