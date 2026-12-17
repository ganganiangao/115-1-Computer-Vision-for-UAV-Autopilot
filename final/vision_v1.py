"""EAB06 影像處理。輸入一律為 BGR，座標為右、上、前，單位 cm。"""
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# lab11 的 debug_recorder 及 YOLOv7 的 models / utils 使用頂層 import。
for folder in ("lab8", "lab9", "lab11"):
    sys.path.insert(0, str(ROOT / folder))

import face1
import lab11_3_rec as lab11


@dataclass
class Target:
    x: float
    y: float
    z: float
    yaw: float = 0.0
    score: float = 0.0


@dataclass
class View:
    markers: dict = field(default_factory=dict)
    ids: tuple = ()
    face: Optional[Target] = None
    doll: str = ""
    confidence: float = 0.0
    mask: Optional[np.ndarray] = None
    scale: float = 1.0
    hud: Optional[np.ndarray] = None


def label(image, text, point, color=(40, 255, 255)):
    face1.put_text(image, text, point, color, 0.51)


class Dolls:
    """使用 lab9_video 的 RGB 前處理和 NMS，避免 import 會直接啟動攝影機的 lab9.py。"""

    def __init__(self, cfg):
        if not cfg.weights.is_file():
            raise FileNotFoundError(cfg.weights)
        import torch
        from models.experimental import attempt_load
        from utils.datasets import letterbox
        from utils.general import non_max_suppression_kpt, scale_coords

        self.torch = torch
        self.letterbox, self.nms, self.scale = letterbox, non_max_suppression_kpt, scale_coords
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.size, self.conf = cfg.img_size, cfg.conf
        # 僅載入本機可信任的 Lab9 完整模型，沿用 lab9/environment.yml 的 torch 設定。
        self.model = attempt_load(str(cfg.weights), map_location=self.device).eval()
        self.model = self.model.half() if self.device == "cuda" else self.model.float()
        names = self.model.names
        self.names = ["".join(c for c in names[i].lower() if c.isalpha()) for i in range(len(names))]
        if set(self.names) != {"snorlax", "gingerbreadman"}:
            raise ValueError(f"Expected lab9 two-class weights, got {names}")

    def detect(self, frame, view):
        image = self.letterbox(frame, self.size, stride=64, auto=True)[0]
        rgb = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
        with self.torch.no_grad():
            batch = self.torch.from_numpy(rgb).to(self.device)
            batch = (batch.half() if self.device == "cuda" else batch.float())[None] / 255
            det = self.nms(self.model(batch)[0], self.conf, 0.65)[0]
            if len(det):
                det[:, :4] = self.scale(batch.shape[2:], det[:, :4], frame.shape).round()
            for x1, y1, x2, y2, conf, index in det.cpu().tolist():
                name = "snorlax" if self.names[int(index)] == "snorlax" else "ginger"
                cv2.rectangle(view.hud, (int(x1), int(y1)), (int(x2), int(y2)), (50, 230, 80), 2)
                label(view.hud, f"{name} {conf:.2f}", (int(x1), max(18, int(y1)-5)))
                if conf > view.confidence:
                    view.doll, view.confidence = name, conf


class Vision:
    def __init__(self, cfg):
        self.cfg = cfg
        self.detector = face1.FaceDetector(str(ROOT / "lab8/haarcascade_frontalface_default.xml"))
        self.tracker = face1.FaceTracker()
        self.last_stage = None
        self.dolls = None
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.params = lab11.make_aruco_params()
        self.aruco = (cv2.aruco.ArucoDetector(self.dictionary, self.params)
                      if hasattr(cv2.aruco, "ArucoDetector") else None)
        self.K, self.D, loaded = face1.load_calibration(str(cfg.calib), (720, 960))
        if not loaded:
            raise ValueError(f"Invalid calibration: {cfg.calib}")
        half = cfg.marker_size / 2
        self.square = np.array([[-half, half, 0], [half, half, 0],
                                [half, -half, 0], [-half, -half, 0]], np.float64)

    def load_dolls(self):
        if self.dolls is None:
            self.dolls = Dolls(self.cfg)

    def pose(self, quad, K):
        # 與 lab11.get_marker_pose 相同的座標定義，兼容無 estimatePoseSingleMarkers 的 OpenCV。
        ok, r, t = cv2.solvePnP(self.square, quad.reshape(4, 2).astype(np.float64),
                               K, self.D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or not np.isfinite(t).all() or not np.isfinite(r).all() or t[2, 0] <= 0:
            return None
        normal = cv2.Rodrigues(r)[0][:, 2]
        yaw = math.degrees(math.atan2(-normal[0], -normal[2]))
        x, y, z = t.ravel().tolist()
        return Target(x, -y, z, yaw)

    def read(self, frame, stage):
        if stage != self.last_stage:
            self.tracker = face1.FaceTracker()
            self.last_stage = stage
        h, w = frame.shape[:2]
        K = np.diag([w / self.cfg.calib_width, h / self.cfg.calib_height, 1.0]) @ self.K
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.aruco:
            corners, ids, _ = self.aruco.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.params)
        view = View(hud=frame.copy())
        if ids is not None:
            view.ids = tuple(map(int, ids.ravel()))
            cv2.aruco.drawDetectedMarkers(view.hud, corners, ids)
            for number, quad in zip(view.ids, corners):
                if number not in (1, 2, 3, 4):
                    continue
                pose = self.pose(quad, K)
                if pose:
                    view.markers[number] = pose
                    p = tuple(np.rint(quad[0].mean(axis=0)).astype(int).tolist())
                    label(view.hud, f"ID{number} {pose.z:.0f}cm", p)

        if stage in ("FACE1", "BACK", "FACE2"):
            accepted, _ = self.detector.detect(frame, only_best=True)
            for box, dist, score, skin, held in self.tracker.update(accepted, K, self.D, self.cfg.face_size):
                # 漏偵測時保留的舊框不可觸發升降。
                z = dist * self.cfg.face_scale
                if held or not face1.FACE_RANGE_CM[0] < z < face1.FACE_RANGE_CM[1]:
                    continue
                x, y, bw, bh = box
                pixel = np.array([[[x + bw/2, y + bh/2]]], np.float64)
                u, v = cv2.undistortPoints(pixel, K, self.D)[0, 0]
                view.face = Target(u*z, -v*z, z, score=score)
                cv2.rectangle(view.hud, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
                label(view.hud, f"face {z:.1f}cm s={score:.1f} skin={skin:.0%}", (x, max(18, y-5)))
                break
        elif stage in ("DOLL1", "DOLL2"):
            self.load_dolls()
            self.dolls.detect(frame, view)
        elif stage in ("LINE_START", "LINE"):
            mask = lab11.preprocess_wall_line(gray, corners, self.cfg.black, lab11.MORPH_KERNEL,
                                              aruco_pad_pct=12)
            view.mask, view.scale = lab11.make_work_mask(mask)
            view.hud = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(view.hud, corners, ids)
        return view


# 影像座標 y 向下。兩條路各有七段，不能僅因為看見 ID2 或另一條支線就結束。
ROUTES = {
    "snorlax": ("UP", "LEFT", "UP", "DL", "RIGHT", "DL", "LEFT"),
    "ginger":  ("UP", "LEFT", "UL", "RIGHT", "UL", "DOWN", "LEFT"),
}
ANGLES = {"UP": -90, "DOWN": 90, "LEFT": 180, "RIGHT": 0, "DL": 135, "UL": -135}


def segments(mask):
    """分解 Lab11 骨架邊，保留岔點及同一條邊內的銳角，排除短突刺。"""
    edges, _ = lab11.skeleton_edges(mask)
    result = []
    for key, edge in edges.items():
        if key < 0:
            continue
        points = cv2.approxPolyDP(edge, 5, False).reshape(-1, 2)
        for a, b in zip(points, points[1:]):
            delta = b - a
            if np.linalg.norm(delta) < 18:
                continue
            for start, end in ((a, b), (b, a)):
                dx, dy = end - start
                angle = math.degrees(math.atan2(dy, dx))
                error, direction = min((abs((angle-v+180) % 360 - 180), k) for k, v in ANGLES.items())
                if error <= 23:
                    result.append((direction, start, end))
    return result


class Wall:
    """保留 Lab11 的去雜訊、骨架、阻尼控制和線寬校正，依玩偶固定每次轉彎的出口。"""

    def __init__(self, route, distance):
        self.route = ROUTES[route]
        self.distance = distance
        self.leg = self.turn_hits = 0
        self.pid = lab11.CrossTrackPID()
        self.width = self.reference = None

    def calibrate(self, view, z):
        # ID1 提供絕對尺度。離開 Marker 後用相對線寬估算牆距。
        if view.mask is not None:
            width = lab11.estimate_line_width(view.mask)
            if width and 4 <= width <= 40:
                self.width = width
                self.reference = width * z / self.distance

    def update(self, view):
        mask = view.mask
        center = np.array(mask.shape[::-1], dtype=float) / 2
        edges = segments(mask)
        leg = self.route[self.leg]
        next_leg = self.route[self.leg+1] if self.leg+1 < len(self.route) else None
        options = []
        for name, a, b in edges:
            if name != leg:
                continue
            path = lab11.resample(np.array([a, b], dtype=np.float32))
            dists = np.linalg.norm(path - center, axis=1)
            idx = int(dists.argmin())
            # 同方向穿越岔路時優先接前方仍有路可走的那一段。
            # 粗膠帶的斜線交點細線化後，兩段水平線之間可能出現約 20px 缺口。
            # follow 在末 6px 會煞停，若前方有同向線段，應在此之前交棒。
            remaining = len(path)-1-idx
            cost = dists[idx] + max(0, 14-remaining)*4
            if dists[idx] <= (105 if self.leg == 0 else 70):
                # 恰好在 T 字交點時，兩條水平邊都碰到中心。指定的出口須優先於直行。
                turn = np.linalg.norm(b-center) <= 23 and any(
                    direction == next_leg and np.linalg.norm(start-b) < 18
                    and np.linalg.norm(end-start) >= 34 for direction, start, end in edges)
                options.append((turn, cost, path, idx))
        if not options:
            self.turn_hits = 0
            self.pid.reset()
            return lab11.Plan("LOST " + leg), None
        turning, _, path, idx = min(options, key=lambda item: (not item[0], item[1]))
        self.turn_hits = self.turn_hits + 1 if turning else 0
        if turning:
            if self.turn_hits >= 2:
                self.leg += 1
                self.turn_hits = 0
                self.pid.reset()
            plan = lab11.Plan(f"TURN {leg} -> {next_leg}", path=path, anchor=path[idx], junction=path[-1])
        else:
            width = lab11.estimate_line_width(mask, path[idx])
            if width and 4 <= width <= 40 and self.reference:
                self.width = 0.85*self.width + 0.15*width
            ratio = self.width / self.reference if self.reference else 1.0
            plan = lab11.follow(path, idx, center, self.pid, False, 15, 11, 65,
                                dist_scale=float(np.clip(1/ratio, 0.5, 1.4)))
            if plan.rc != lab11.HOVER:
                lr, _, ud, _ = plan.rc
                fb = -8 if ratio > 1.22 else 6 if ratio < 0.80 else 0
                plan.rc = (lr, fb, ud, 0)
        if view.hud is not None:
            lab11.draw_overlay(view.hud, [], plan, view.scale, plan.rc, 65)
        z = self.distance*self.reference/self.width if self.reference else None
        return plan, z
