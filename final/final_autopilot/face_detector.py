"""Lab8 新版 (face1.py) A4 彩色人臉防誤判偵測 + solvePnP 距離估計模組（固定使用 Tello 相機內參）。

完整整合 lab8/face1.py 核心演算法並保留跳幀節流效能最佳化：
- Haar-cascade `detectMultiScale3(..., outputRejectLevels=True)` 信心分數過濾 (`score >= FACE_MIN_SCORE`)
- `YCrCb` 中心區域膚色佔比過濾 (`skin >= FACE_MIN_SKIN_RATIO`)，排除白板、木牆與背景雜物
- 正方形 A4 人臉平面 `solvePnP(SOLVEPNP_IPPE)`（`FACE_SIZE_CM = 17.0`）
- `FaceTracker` 具框位置 EMA (`0.35`)、距離 EMA (`0.25`)、連續確認 (`MIN_HITS=3`) 與短暫漏幀容忍 (`MAX_MISSED=4`)
- 跳幀節流 (`FACE_EVERY_N_FRAMES=4`, `FACE_MIN_INTERVAL_S=0.12`) + 可選縮圖加速 (`FACE_PROC_SCALE`)，維持主迴圈 30 FPS
"""

from dataclasses import dataclass
import os
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    from . import config as cfg
except ImportError:
    import config as cfg


@dataclass
class FaceDetection:
    box: Tuple[int, int, int, int]   # (x, y, w, h) in full-res image coordinates
    dist_cm: float
    cx: float
    cy: float
    hits: int
    score: float = 0.0
    skin: float = 0.0
    held: bool = False               # True 代表本幀短暫漏偵測但仍在 MAX_MISSED 維持追蹤中


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def estimate_face_distance_cm(
    box,
    K: np.ndarray,
    D: np.ndarray,
    face_size_cm: float = cfg.FACE_SIZE_CM,
) -> Optional[float]:
    """沿用 lab8/face1.py：以正方形平面 solvePnP (SOLVEPNP_IPPE) 計算 A4 人臉距離 (cm)。"""
    x, y, w, h = box
    half = face_size_cm / 2.0
    objp = np.array(
        [
            [-half, -half, 0.0],
            [ half, -half, 0.0],
            [ half,  half, 0.0],
            [-half,  half, 0.0],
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
    """整合 lab8/face1.py（detectMultiScale3 + YCrCb 膚色濾波 + FaceTracker）與跳幀節流。"""

    def __init__(
        self,
        K: np.ndarray,
        D: np.ndarray,
        cascade_path: str = cfg.HAAR_CASCADE_XML,
        face_size_cm: float = cfg.FACE_SIZE_CM,
        min_hits: int = cfg.FACE_MIN_HITS,
        max_missed: int = cfg.FACE_MAX_MISSED,
        every_n_frames: int = cfg.FACE_EVERY_N_FRAMES,
        min_interval_s: float = cfg.FACE_MIN_INTERVAL_S,
        proc_scale: float = cfg.FACE_PROC_SCALE,
        min_neighbors: int = cfg.FACE_MIN_NEIGHBORS,
        only_best: bool = True,
    ):
        if not os.path.exists(cascade_path):
            raise FileNotFoundError(f"找不到 Haar cascade 檔案: {cascade_path}")
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError(f"無法載入 Haar cascade: {cascade_path}")
        self.clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))

        self.K = K.astype(np.float64)
        self.D = D.astype(np.float64)
        self.face_size_cm = float(face_size_cm)
        self.min_hits = int(min_hits)
        self.max_missed = int(max_missed)
        self.every_n_frames = max(1, int(every_n_frames))
        self.min_interval_s = max(0.0, float(min_interval_s))
        self.proc_scale = float(np.clip(proc_scale, 0.25, 1.0))
        self.min_neighbors = max(1, int(min_neighbors))
        self.only_best = bool(only_best)
        self.face_scale_k = 1.0

        self._tracks: List[dict] = []
        self._cached: List[FaceDetection] = []
        self.last_rejected: List[Tuple[Tuple[int, int, int, int], float, float]] = []
        self._frame_count: int = 0
        self._last_run_ts: float = 0.0
        self.last_infer_ms: float = 0.0

    def reset(self) -> None:
        self._tracks = []
        self._cached = []
        self.last_rejected = []
        self._frame_count = 0
        self._last_run_ts = 0.0

    @staticmethod
    def _skin_ratio(bgr_frame: np.ndarray, box: Tuple[int, int, int, int]) -> float:
        """沿用 face1.py：計算偵測框內縮 10% 中心區域的 YCrCb 膚色像素比例。"""
        x, y, w, h = box
        fh, fw = bgr_frame.shape[:2]
        mx, my = int(w * 0.1), int(h * 0.1)
        x1, y1 = max(0, x + mx), max(0, y + my)
        x2, y2 = min(fw, x + w - mx), min(fh, y + h - my)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        roi = bgr_frame[y1:y2, x1:x2]
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, (20, 133, 75), (245, 180, 128))
        return float(np.count_nonzero(mask)) / float(mask.size)

    def _detect_candidates(
        self, bgr_frame: np.ndarray
    ) -> Tuple[List[Tuple[Tuple[int, int, int, int], float, float]], List[Tuple[Tuple[int, int, int, int], float, float]]]:
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        s = self.proc_scale
        if s < 0.99:
            proc_gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            min_sz = (
                max(20, int(round(cfg.FACE_MIN_SIZE[0] * s))),
                max(20, int(round(cfg.FACE_MIN_SIZE[1] * s))),
            )
        else:
            proc_gray = gray
            min_sz = cfg.FACE_MIN_SIZE

        proc_gray = cv2.GaussianBlur(proc_gray, (3, 3), 0)
        if cfg.FACE_USE_CLAHE:
            proc_gray = self.clahe.apply(proc_gray)

        rects, _levels, weights = self.cascade.detectMultiScale3(
            proc_gray,
            scaleFactor=cfg.FACE_SCALE_FACTOR,
            minNeighbors=self.min_neighbors,
            minSize=min_sz,
            flags=cv2.CASCADE_SCALE_IMAGE,
            outputRejectLevels=True,
        )
        if len(rects) == 0:
            return [], []

        inv_s = 1.0 / s
        weights_arr = np.array(weights, dtype=np.float64).reshape(-1)
        candidates = [
            (
                (
                    int(round(r[0] * inv_s)),
                    int(round(r[1] * inv_s)),
                    int(round(r[2] * inv_s)),
                    int(round(r[3] * inv_s)),
                ),
                float(sc),
            )
            for r, sc in zip(rects, weights_arr)
        ]
        candidates.sort(key=lambda item: item[1], reverse=True)

        accepted: List[Tuple[Tuple[int, int, int, int], float, float]] = []
        rejected: List[Tuple[Tuple[int, int, int, int], float, float]] = []
        for (x, y, w, h), score in candidates:
            cx, cy = x + w / 2.0, y + h / 2.0
            if any(kx < cx < kx + kw and ky < cy < ky + kh for (kx, ky, kw, kh), _, _ in accepted):
                continue
            skin = self._skin_ratio(bgr_frame, (x, y, w, h))
            if score >= cfg.FACE_MIN_SCORE and skin >= cfg.FACE_MIN_SKIN_RATIO:
                accepted.append(((x, y, w, h), score, skin))
            else:
                rejected.append(((x, y, w, h), score, skin))

        if self.only_best and len(accepted) > 1:
            rejected.extend(accepted[1:])
            accepted = accepted[:1]
        return accepted, rejected

    def _update_tracker(
        self, detections: List[Tuple[Tuple[int, int, int, int], float, float]]
    ) -> List[FaceDetection]:
        matched_tracks = set()
        used_dets = set()

        pairs = []
        for ti, tr in enumerate(self._tracks):
            for di, (det_box, _, _) in enumerate(detections):
                ov = _iou(tr["box"], det_box)
                if ov >= cfg.FACE_MATCH_IOU_THRESH:
                    pairs.append((ov, ti, di))
        pairs.sort(reverse=True)

        for _, ti, di in pairs:
            if ti in matched_tracks or di in used_dets:
                continue
            matched_tracks.add(ti)
            used_dets.add(di)

            tr = self._tracks[ti]
            det_box, score, skin = detections[di]
            tr["box"] = [
                cfg.FACE_BOX_EMA_ALPHA * det_box[k] + (1.0 - cfg.FACE_BOX_EMA_ALPHA) * tr["box"][k]
                for k in range(4)
            ]
            # 直接用原始 det_box 計算 solvePnP，避免「框 EMA + 距離 EMA」雙重平滑造成 ~1 秒距離延遲
            d = estimate_face_distance_cm(det_box, self.K, self.D, self.face_size_cm)
            if d is not None:
                tr["dist"] = cfg.FACE_DIST_EMA_ALPHA * d + (1.0 - cfg.FACE_DIST_EMA_ALPHA) * tr["dist"]
            tr["score"] = score
            tr["skin"] = skin
            tr["hits"] += 1
            tr["missed"] = 0

        next_tracks = []
        for ti, tr in enumerate(self._tracks):
            if ti not in matched_tracks:
                tr["missed"] += 1
            if tr["missed"] <= self.max_missed:
                next_tracks.append(tr)

        for di, (det_box, score, skin) in enumerate(detections):
            if di in used_dets:
                continue
            d = estimate_face_distance_cm(det_box, self.K, self.D, self.face_size_cm)
            if d is not None:
                next_tracks.append(
                    {
                        "box": [float(v) for v in det_box],
                        "dist": d,
                        "score": score,
                        "skin": skin,
                        "hits": 1,
                        "missed": 0,
                    }
                )

        self._tracks = next_tracks

        lo, hi = cfg.FACE_RANGE_CM
        results: List[FaceDetection] = []
        for tr in self._tracks:
            if tr["hits"] >= self.min_hits:
                dist_cm = tr["dist"] * self.face_scale_k
                if lo <= dist_cm <= hi:
                    box = tuple(int(round(v)) for v in tr["box"])
                    x, y, w, h = box
                    results.append(
                        FaceDetection(
                            box=box,
                            dist_cm=dist_cm,
                            cx=x + w / 2.0,
                            cy=y + h / 2.0,
                            hits=tr["hits"],
                            score=tr["score"],
                            skin=tr["skin"],
                            held=(tr["missed"] > 0),
                        )
                    )
        results.sort(key=lambda det: det.dist_cm)
        return results

    def detect(self, frame: np.ndarray, force: bool = False) -> List[FaceDetection]:
        """節流執行新版 A4 人臉偵測（需傳入 BGR 彩色影像以執行 YCrCb 膚色過濾）。"""
        if frame.ndim == 2:
            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        else:
            bgr_frame = frame

        now = time.time()
        self._frame_count += 1
        if not force:
            due_frame = (self._frame_count == 1) or (self._frame_count % self.every_n_frames == 0)
            due_time = (now - self._last_run_ts) >= self.min_interval_s
            if not (due_frame and due_time):
                return list(self._cached)

        t0 = time.time()
        self._last_run_ts = now
        accepted, rejected = self._detect_candidates(bgr_frame)
        self.last_rejected = rejected
        confirmed = self._update_tracker(accepted)
        self._cached = confirmed
        self.last_infer_ms = (time.time() - t0) * 1000.0
        return list(confirmed)

    @staticmethod
    def draw(frame: np.ndarray, detections: List[FaceDetection], rejected=None) -> None:
        if rejected:
            for (x, y, w, h), score, skin in rejected:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 255), 1)
                lbl = f"rej s={score:.1f} sk={skin:.0%}"
                cv2.putText(frame, lbl, (x, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, lbl, (x, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)

        for det in detections:
            x, y, w, h = det.box
            color = (0, 200, 120) if det.held else (0, 255, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            label = f"FACE {det.dist_cm:.1f}cm (s={det.score:.1f} sk={det.skin:.0%})"
            org = (x, max(22, y - 8))
            cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 2, cv2.LINE_AA)
