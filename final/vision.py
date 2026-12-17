"""影像偵測：ArUco marker、人臉、娃娃。

所有 marker 座標都換算成「無人機水平時」的座標，已修正鏡頭朝下的角度：
    lat   marker 在右邊為正          fwd   marker 在正前方多遠
    above 無人機比 marker 中心高多少   yaw   機頭相對「正對 marker」偏右為正
"""
import math
import os
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np

import config as cfg


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def load_calibration(path=cfg.CALIBRATION):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    k, d = fs.getNode("intrinsic").mat(), fs.getNode("distortion").mat()
    fs.release()
    if k is None or d is None:
        raise SystemExit(f"讀不到相機校正檔: {path}")
    return k, d


# =============================================================== ArUco
@dataclass
class Marker:
    id: int
    corners: np.ndarray
    cx: float
    cy: float
    size: float         # 平均邊長 (px)
    lat: float
    fwd: float
    above: float
    yaw: float
    yaw_ok: bool        # marker 夠大，yaw 才可信


class MarkerDetector:
    def __init__(self, k, d):
        self.k, self.d = k, d
        ar = cv2.aruco
        self.dictionary = ar.getPredefinedDictionary(ar.DICT_4X4_50)
        if hasattr(ar, "ArucoDetector"):            # OpenCV >= 4.7
            p = ar.DetectorParameters()
        else:
            p = ar.DetectorParameters_create()
        p.minMarkerPerimeterRate = 0.02             # 400cm 處 marker 邊長只剩約 35px
        p.cornerRefinementMethod = ar.CORNER_REFINE_SUBPIX
        p.cornerRefinementWinSize = 3
        if hasattr(ar, "ArucoDetector"):
            self._detect = ar.ArucoDetector(self.dictionary, p).detectMarkers
        else:
            self._detect = lambda g: ar.detectMarkers(g, self.dictionary, parameters=p)
        s = cfg.MARKER_CM / 2
        self.obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)

    def __call__(self, gray):
        corners, ids, _ = self._detect(gray)
        if ids is None:
            return []
        return [self._pose(int(i), c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners)]

    def _pose(self, mid, pts):
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(
            self.obj, pts.astype(np.float64).reshape(-1, 1, 2), self.k, self.d,
            flags=cv2.SOLVEPNP_IPPE_SQUARE)
        # 平面 marker 有兩個姿態解；板子是直立的，所以俯仰角最接近鏡頭傾角的才是對的
        best = None
        errs = np.asarray(errs).ravel()
        for r, t, e in zip(rvecs, tvecs, errs):
            normal = cv2.Rodrigues(r)[0][:, 2]
            pitch = math.degrees(math.atan2(normal[1], -normal[2]))
            yaw = math.degrees(math.atan2(normal[0], -normal[2]))
            cost = abs(pitch - cfg.CAMERA_TILT_DEG) + 12.0 * float(e - errs.min())
            if best is None or cost < best[0]:
                best = (cost, yaw, np.asarray(t).ravel())
        _, yaw, (tx, ty, tz) = best
        size = float(np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1).mean())
        c, s = math.cos(math.radians(cfg.CAMERA_TILT_DEG)), math.sin(math.radians(cfg.CAMERA_TILT_DEG))
        cx, cy = pts.mean(axis=0)
        return Marker(mid, pts, float(cx), float(cy), size, float(tx),
                      float(tz * c - ty * s), float(ty * c + tz * s), yaw, size >= 60)


# =============================================================== 人臉
@dataclass
class Face:
    x: int
    y: int
    w: int
    h: int
    conf: float
    lat: float
    dist: float
    up: float           # 臉比畫面中央高多少 (cm)


class FaceDetector:
    """Haar 正面人臉 (alt2，抓不到才用 lab8 的 default)。

    直接用原始灰階，不做直方圖均衡化：照片貼在大片白板上時，均衡化會讓臉部對比變差。
    以模擬畫面比較 (戴眼鏡與沒戴各 21 張)：均衡化抓到 4~12 張，原始灰階 + alt2 全部抓到。
    """

    def __init__(self, k):
        self.f, self.cx, self.cy = float(k[0, 0]), float(k[0, 2]), float(k[1, 2])
        paths = [cfg.FACE_CASCADE]
        if hasattr(cv2, "data"):
            paths.insert(0, os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_alt2.xml"))
        self.cascades = [c for c in map(cv2.CascadeClassifier, paths) if not c.empty()]
        if not self.cascades:
            raise SystemExit(f"讀不到人臉分類器: {paths}")

    def __call__(self, gray):
        for c in self.cascades:
            rects, _, weights = c.detectMultiScale3(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(cfg.FACE_MIN_PX,) * 2, outputRejectLevels=True)
            if len(rects):
                out = []
                for (x, y, w, h), conf in zip(rects, np.ravel(weights)):
                    dist = self.f * cfg.FACE_W / w
                    out.append(Face(int(x), int(y), int(w), int(h), float(conf),
                                    (x + w / 2 - self.cx) / self.f * dist, dist,
                                    (self.cy - y - h / 2) / self.f * dist))
                return out
        return []


class FaceTrack:
    """連續多幀在差不多的位置與大小出現，才當作真的人臉。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.face, self.hits, self.t = None, 0, -1e9

    def update(self, faces, t):
        pick = None
        if self.face is not None and t - self.t < 0.8:
            near = [f for f in faces
                    if math.hypot(f.x + f.w / 2 - self.face.x - self.face.w / 2,
                                  f.y + f.h / 2 - self.face.y - self.face.h / 2) < 0.9 * self.face.w
                    and 0.65 < f.w / self.face.w < 1.55]
            if near:
                pick = max(near, key=lambda f: f.conf)
                self.hits += 1
                a = 0.4
                pick.dist = a * pick.dist + (1 - a) * self.face.dist
                pick.lat = a * pick.lat + (1 - a) * self.face.lat
        elif faces:
            pick, self.hits = max(faces, key=lambda f: f.conf), 1
        if pick is not None:
            self.face, self.t = pick, t

    def confirmed(self, t, max_age=0.5):
        return self.face if self.hits >= cfg.FACE_HITS and t - self.t <= max_age else None


# =============================================================== 娃娃
DOLL_NAMES = ("snorlax", "gingerbread")     # 順序同 lab9 的類別 0, 1
_ANCHORS = (((10, 13), (16, 30), (33, 23)),
            ((30, 61), (62, 45), (59, 119)),
            ((116, 90), (156, 198), (373, 326)))
_STRIDES = (8, 16, 32)


@dataclass
class Doll:
    kind: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self):
        return (self.x1 + self.x2) / 2

    @property
    def cy(self):
        return (self.y1 + self.y2) / 2


class DollDetector:
    """YOLOv7-tiny (cv2.dnn)。start() 後在背景執行緒推論，主迴圈不等待。"""

    def __init__(self):
        self.net = cv2.dnn.readNetFromONNX(cfg.DOLL_MODEL)
        self.outs = self.net.getUnconnectedOutLayersNames()
        self._cond = threading.Condition()
        self._job, self._result, self._stop, self._thread = None, None, False, None
        self.ms = 0.0
        self.infer(np.zeros((cfg.FRAME_H, cfg.FRAME_W, 3), np.uint8))   # 暖機

    def infer(self, bgr):
        t0 = cv2.getTickCount()
        self.net.setInput(cv2.dnn.blobFromImage(bgr, 1 / 255.0, (640, 480), swapRB=True))
        boxes, scores, kinds = [], [], []
        for out in self.net.forward(self.outs):
            _, _, h, w = out.shape
            level = {80: 0, 40: 1, 20: 2}[w]
            o = 1.0 / (1.0 + np.exp(-np.clip(out.reshape(3, 7, h, w), -50, 50)))
            conf = o[:, 4:5] * o[:, 5:]
            for a, c, gy, gx in zip(*np.where(conf > cfg.DOLL_CONF)):
                px, py, pw, ph = o[a, :4, gy, gx]
                s = _STRIDES[level]
                bw, bh = (pw * 2) ** 2 * _ANCHORS[level][a][0], (ph * 2) ** 2 * _ANCHORS[level][a][1]
                bx, by = (px * 2 - 0.5 + gx) * s, (py * 2 - 0.5 + gy) * s
                boxes.append([float(bx - bw / 2), float(by - bh / 2), float(bw), float(bh)])
                scores.append(float(conf[a, c, gy, gx]))
                kinds.append(int(c))
        dets = []
        if boxes:
            keep = cv2.dnn.NMSBoxes(boxes, scores, cfg.DOLL_CONF, 0.5)
            kx, ky = bgr.shape[1] / 640.0, bgr.shape[0] / 480.0
            for i in np.ravel(keep):
                x, y, w, h = boxes[i]
                dets.append(Doll(DOLL_NAMES[kinds[i]], scores[i], x * kx, y * ky, (x + w) * kx, (y + h) * ky))
        self.ms = (cv2.getTickCount() - t0) / cv2.getTickFrequency() * 1000
        return dets

    # ---- 背景執行
    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, bgr, context):
        """送最新影格；還沒開始處理的舊影格直接被取代。context 會跟著結果一起回來。"""
        if self._thread is None:                    # 模擬時用同步模式，結果才可重現
            self._result = (self.infer(bgr), context)
            return
        with self._cond:
            self._job = (bgr, context)
            self._cond.notify()

    def poll(self):
        with self._cond:
            r, self._result = self._result, None
        return r

    def _loop(self):
        while True:
            with self._cond:
                while self._job is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                bgr, context = self._job
                self._job = None
            try:
                result = (self.infer(bgr), context)
            except cv2.error as e:
                print(f"[DOLL] 推論失敗: {e}")
                continue
            with self._cond:
                self._result = result

    def close(self):
        with self._cond:
            self._stop = True
            self._cond.notify()


def doll_under_marker(d, m):
    """第一段：娃娃必須在 Marker 1 正下方、大小合理。木牆整片誤判會在這裡被擋掉。"""
    h, w = d.y2 - d.y1, d.x2 - d.x1
    return (abs(d.cx - m.cx) < 2.2 * m.size and 0.4 * m.size < d.cy - m.cy < 5.0 * m.size
            and 0.6 * m.size < h < 3.4 * m.size and w < 3.2 * m.size)


def doll_in_hole(d):
    """第四段：沒有 marker 可參考，只過濾過大、過小、太偏的框。"""
    h, w = d.y2 - d.y1, d.x2 - d.x1
    area = w * h / (cfg.FRAME_W * cfg.FRAME_H)
    return (0.003 < area < 0.35 and w < 0.6 * cfg.FRAME_W and 0.5 < h / max(w, 1) < 2.6
            and abs(d.cx - cfg.FRAME_W / 2) < 0.4 * cfg.FRAME_W)


@dataclass
class DollVote:
    votes: list = field(default_factory=list)

    def add(self, kind, conf):
        self.votes.append((kind, conf))

    def result(self):
        """票數夠且一面倒才決定；分歧時繼續看。只採計最近 12 票。"""
        recent = self.votes[-12:]
        if len(recent) < cfg.DOLL_VOTES:
            return None
        total = sum(c for _, c in recent)
        for kind in DOLL_NAMES:
            mine = [c for k, c in recent if k == kind]
            if len(mine) >= cfg.DOLL_VOTES and sum(mine) >= cfg.DOLL_SHARE * total:
                return kind
        return None

    def __str__(self):
        n = [sum(k == kind for k, _ in self.votes) for kind in DOLL_NAMES]
        return f"S{n[0]}/G{n[1]}"
