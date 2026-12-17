"""
lab10_sim.py — Lab10 直線賽道「追線演算法」模擬器（不需要無人機）

用一張合成的牆面圖（矩形黑線 + ArUco ID 2）模擬 Tello 前鏡頭看到的畫面，
把 lab10_rect.py 的 State 2（追線 + 轉角）與 State 3（終點對齊）邏輯搬過來測試。

模擬從「S1 已對齊完成、剛進入 S2」開始：鏡頭正對起點 ArUco，方向 RIGHT。

------------------------------------------------------------------
執行方式
------------------------------------------------------------------
  有螢幕（手動模式，用 WASD 移動鏡頭）：
      python lab10_sim.py

  有螢幕（自動模式，演算法自己飛，你看它怎麼飛）：
      python lab10_sim.py --auto

  沒有螢幕（自動跑完一圈，輸出影片與報告）：
      python lab10_sim.py --headless
      python lab10_sim.py --headless --noise 2 --tilt 3 --out run.mp4

------------------------------------------------------------------
視窗按鍵（手動 / 自動模式）
------------------------------------------------------------------
  w / a / s / d : 鏡頭往 上 / 左 / 下 / 右 移動（模擬無人機移動）
  空白鍵        : 切換 手動 <-> 自動（自動時演算法的 RC 指令會直接移動鏡頭）
  f             : 切換 置中方式：帶狀質心 <-> 擬合直線
  + / -         : 調整手動每次移動的距離
  p             : 暫停 / 繼續（自動模式）
  r             : 重置回起點
  q 或 ESC      : 離開

畫面上的箭頭：
  綠色箭頭  = 沿線前進方向（LINE_SPEED）
  橘色箭頭  = 置中修正方向（center_pid 輸出）
  左下角 HINT 會告訴你手動模式下該按哪個鍵

------------------------------------------------------------------
與 lab10_rect.py 的對應
------------------------------------------------------------------
  preprocess_wall_line / analyze_nine_grid_and_strips / DIR_CONFIG /
  follow_line_step / 轉角確認 / 衝過頭補轉 / 終點判斷  → 與 lab10_rect.py 相同邏輯
  差異：
    1. SimplePID.update() 多一個 now 參數（用模擬時鐘，headless 才能快轉）
    2. 沒有 IMU（yaw 鎖定、前後阻尼在平面模擬中沒有意義，省略）
    3. S3 用 ArUco 在畫面中的像素位置對齊（沒有相機校正檔，不算 3D 姿態）
"""

import argparse
import math
import time

import cv2
import cv2.aruco as aruco
import numpy as np

# ==========================================
# 演算法參數（與 lab10_rect.py 相同，改這裡測試）
# ==========================================
ARUCO_ID = 2
ARUCO_CONFIRM_FRAMES = 30

BLACK_THRESH = 63
MORPH_KERNEL = 7

LINE_SPEED = 17
CENTER_KP = 0.075
CENTER_KD = 0.040
CENTER_DEADBAND = 20.0
CENTER_MAX = 15

CELL_FILL_THRESH = 0.08
BAND_EMPTY_THRESH = 0.025

MIN_LEAVE_TIME = 16.0
MIN_SEGMENT_TIME = 2.8
TURN_CONFIRM_FRAMES = 3
LOST_CORNER_FRAMES = 4

# 終點判斷方式：
#   "time"  : lab10_rect.py 目前的做法（方向 RIGHT 且總時間 > MIN_LEAVE_TIME）
#   "leave" : 先離開起點（連續 LEAVE_FRAMES 幀看不到 ID 2），且至少轉過 MIN_TURNS_BEFORE_END 次，再看到就是終點
END_DETECT = "time"
LEAVE_FRAMES = 15
MIN_TURNS_BEFORE_END = 4

# 擬合直線（按 f 切換）
USE_FIT_LINE = False
FIT_MIN_POINTS = 300
SLOPE_DEADBAND_DEG = 5.0
MAX_SLOPE = 1.0
FF_GAIN = 1.0

# ==========================================
# 模擬環境參數
# ==========================================
FRAME_W, FRAME_H = 960, 720     # Tello 串流解析度
PX_PER_CM = 5.75                # 95 cm 距離、約 82° 水平視角時，畫面上 1 cm ≈ 5.75 px
TRACK_W_CM = 300.0              # 矩形賽道寬
TRACK_H_CM = 170.0              # 矩形賽道高
TRACK_MARGIN_CM = 90.0          # 賽道外圍留白
LINE_W_CM = 4.0                 # 黑線寬度（太細時單格佔比會低於 CELL_FILL_THRESH）
MARKER_CM = 15.0                # ArUco 邊長
MARKER_POS = 0.62               # ArUco 在底邊的位置（0 = 左下角，1 = 右下角）
RC_TO_CMS = 1.0                 # RC 指令 1 ≈ 1 cm/s
VEL_TAU = 0.35                  # 速度反應時間常數（秒），模擬無人機慣性
FIXED_DT = 1.0 / 30.0           # 自動模式每幀模擬時間（30 fps）
MANUAL_STEP_CM = 3.0            # 手動模式每按一次移動距離

CELL_NAMES = ["TL", "TC", "TR", "ML", "MC", "MR", "BL", "BC", "BR"]

# 每個方向的設定（與 lab10_rect.py 的 DIR_CONFIG 相同）
DIR_CONFIG = {
    "RIGHT": {"axis": "lr", "sign": +1, "front_band": "right",  "next_cells": (1, 0), "next": "UP"},
    "UP":    {"axis": "ud", "sign": +1, "front_band": "top",    "next_cells": (3, 6), "next": "LEFT"},
    "LEFT":  {"axis": "lr", "sign": -1, "front_band": "left",   "next_cells": (7, 8), "next": "DOWN"},
    "DOWN":  {"axis": "ud", "sign": -1, "front_band": "bottom", "next_cells": (5, 2), "next": "RIGHT"},
}


# ==========================================
# OpenCV 新舊版 ArUco API 相容
# ==========================================
_DICT = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
if hasattr(aruco, "ArucoDetector"):                      # OpenCV >= 4.7
    _PARAMS = aruco.DetectorParameters()
    _DETECTOR = aruco.ArucoDetector(_DICT, _PARAMS)

    def detect_markers(gray):
        return _DETECTOR.detectMarkers(gray)
else:                                                    # OpenCV <= 4.6（lab10_rect.py 用的版本）
    _PARAMS = aruco.DetectorParameters_create()

    def detect_markers(gray):
        return aruco.detectMarkers(gray, _DICT, parameters=_PARAMS)


def make_marker_image(marker_id, size_px):
    if hasattr(aruco, "generateImageMarker"):
        return aruco.generateImageMarker(_DICT, marker_id, size_px)
    return aruco.drawMarker(_DICT, marker_id, size_px)


# ==========================================
# PID（與 lab10_rect.py 相同，只是時間由外部傳入）
# ==========================================
class SimplePID:
    def __init__(self, kp, ki, kd, min_output=12, max_output=28, deadband=3.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.min_output = min_output
        self.max_output = max_output
        self.deadband = deadband
        self.prev_error = 0.0
        self.integral = 0.0
        self.prev_time = None

    def reset(self, now=None):
        self.prev_error = 0.0
        self.integral = 0.0
        self.prev_time = now

    def update(self, error, now, custom_max=None):
        if self.prev_time is None:
            self.prev_time = now
        dt = max(0.001, now - self.prev_time)

        if abs(error) <= self.deadband:
            self.prev_error = error
            self.prev_time = now
            return 0

        self.integral = max(-50.0, min(50.0, self.integral + error * dt))
        derivative = (error - self.prev_error) / dt
        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)

        self.prev_error = error
        self.prev_time = now

        if self.min_output > 0:
            if 0 < output < self.min_output:
                output = self.min_output
            elif -self.min_output < output < 0:
                output = -self.min_output

        max_lim = custom_max if custom_max is not None else self.max_output
        return int(max(-max_lim, min(max_lim, output)))


# ==========================================
# 影像處理（與 lab10_rect.py 相同）
# ==========================================
def preprocess_wall_line(bgr_frame, corners, thresh_val, morph_size):
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, thresh_val, 255, cv2.THRESH_BINARY_INV)

    if corners is not None:
        for c in corners:
            pts = c[0].astype(np.int32)
            x, y, w, h = cv2.boundingRect(pts)
            pad = 15
            cv2.rectangle(mask,
                          (max(0, x - pad), max(0, y - pad)),
                          (min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)),
                          0, -1)

    k = max(3, morph_size | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def analyze_nine_grid_and_strips(mask, display_frame):
    h, w = mask.shape
    margin_x = int(w * 0.125)
    margin_y = int(h * 0.125)
    cw, ch = (w - 2 * margin_x) // 3, (h - 2 * margin_y) // 3

    ratios, active, active_names = [], [], []
    for r in range(3):
        for c in range(3):
            idx = r * 3 + c
            x1, y1 = margin_x + c * cw, margin_y + r * ch
            x2, y2 = x1 + cw, y1 + ch
            fill_ratio = cv2.countNonZero(mask[y1:y2, x1:x2]) / float(cw * ch)
            is_on = fill_ratio >= CELL_FILL_THRESH
            ratios.append(fill_ratio)
            active.append(is_on)
            if is_on:
                active_names.append(CELL_NAMES[idx])
            color = (0, 0, 255) if is_on else (120, 120, 120)
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2 if is_on else 1)
            cv2.putText(display_frame, f"{CELL_NAMES[idx]}:{fill_ratio:.2f}",
                        (x1 + 4, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    bands = {
        "top": (ratios[0] + ratios[1] + ratios[2]) / 3.0,
        "bottom": (ratios[6] + ratios[7] + ratios[8]) / 3.0,
        "left": (ratios[0] + ratios[3] + ratios[6]) / 3.0,
        "right": (ratios[2] + ratios[5] + ratios[8]) / 3.0,
    }

    y1, y2 = int(h * 0.33), int(h * 0.67)
    M_h = cv2.moments(mask[y1:y2, :])
    strip_err_x = 0.0
    if M_h["m00"] > 0:
        cx = int(M_h["m10"] / M_h["m00"])
        cy = int(M_h["m01"] / M_h["m00"]) + y1
        cv2.circle(display_frame, (cx, cy), 7, (255, 255, 0), -1)
        strip_err_x = cx - (w / 2.0)

    x1, x2 = int(w * 0.33), int(w * 0.67)
    M_v = cv2.moments(mask[:, x1:x2])
    strip_err_y = 0.0
    if M_v["m00"] > 0:
        cx = int(M_v["m10"] / M_v["m00"]) + x1
        cy = int(M_v["m01"] / M_v["m00"])
        cv2.circle(display_frame, (cx, cy), 7, (255, 0, 255), -1)
        strip_err_y = (h / 2.0) - cy

    return active, active_names, ratios, bands, strip_err_x, strip_err_y


def fit_line_offset_slope(mask, horizontal, display_frame):
    """擬合直線：回傳 (ok, err, slope, angle_deg)，err 與 strip_err 同號"""
    h, w = mask.shape
    if horizontal:
        x_off, y_off = int(w * 0.2), 0
        roi = mask[:, x_off:int(w * 0.8)]
    else:
        x_off, y_off = 0, int(h * 0.2)
        roi = mask[y_off:int(h * 0.8), :]

    pts = cv2.findNonZero(roi)
    if pts is None or len(pts) < FIT_MIN_POINTS:
        return False, 0.0, 0.0, 0.0
    pts = pts.reshape(-1, 2)[::4].astype(np.float32)
    pts[:, 0] += x_off
    pts[:, 1] += y_off

    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
    if horizontal:
        if abs(vx) < 0.2:
            return False, 0.0, 0.0, 0.0
        y_c = y0 + (w / 2.0 - x0) * vy / vx
        err = (h / 2.0) - y_c
        slope = -vy / vx
    else:
        if abs(vy) < 0.2:
            return False, 0.0, 0.0, 0.0
        x_c = x0 + (h / 2.0 - y0) * vx / vy
        err = x_c - (w / 2.0)
        slope = -vx / vy

    p1 = (int(x0 - vx * 1500), int(y0 - vy * 1500))
    p2 = (int(x0 + vx * 1500), int(y0 + vy * 1500))
    cv2.line(display_frame, p1, p2, (0, 200, 0), 2)
    return True, float(err), float(slope), math.degrees(math.atan(slope))


def slope_feedforward(along_speed, slope, angle_deg):
    if abs(angle_deg) < SLOPE_DEADBAND_DEG:
        return 0
    s = max(-MAX_SLOPE, min(MAX_SLOPE, slope))
    return int(round(along_speed * s * FF_GAIN))


def follow_line_step(move_dir, bands, active, strip_err_x, strip_err_y, center_pid, now, fit=None):
    """依目前方向算出沿線速度、置中速度與轉角條件（與 lab10_rect.py 相同）"""
    cfg = DIR_CONFIG[move_dir]
    along = cfg["sign"] * LINE_SPEED
    ff = 0

    if cfg["axis"] == "lr":
        active_err = strip_err_y
        if fit is not None and fit[0]:
            active_err = fit[1]
            ff = slope_feedforward(along, fit[2], fit[3])
        center_out = center_pid.update(active_err, now)
        lr_speed, up_speed = along, center_out + ff
    else:
        active_err = strip_err_x
        if fit is not None and fit[0]:
            active_err = fit[1]
            ff = slope_feedforward(along, fit[2], fit[3])
        center_out = center_pid.update(active_err, now)
        lr_speed, up_speed = center_out + ff, along

    front_empty = bands[cfg["front_band"]] < BAND_EMPTY_THRESH
    next_has_line = any(active[i] for i in cfg["next_cells"])
    turn_cond = front_empty and next_has_line
    return lr_speed, up_speed, active_err, center_out, ff, turn_cond, cfg["next"]


# ==========================================
# 模擬牆面
# ==========================================
class World:
    def __init__(self, noise=1, tilt_deg=0.0, seed=0):
        rng = np.random.default_rng(seed)
        ppc = PX_PER_CM
        self.W = int((TRACK_W_CM + 2 * TRACK_MARGIN_CM) * ppc)
        self.H = int((TRACK_H_CM + 2 * TRACK_MARGIN_CM) * ppc)

        # 牆面底色（淺木色）+ 光線漸層
        img = np.zeros((self.H, self.W, 3), np.float32)
        img[:] = (175, 200, 215)
        grad = np.linspace(-12, 12, self.W, dtype=np.float32)[None, :, None]
        img += grad
        if noise >= 1:   # 木紋：細長、偏暗的線
            for _ in range(int(140 * noise)):
                y = rng.integers(0, self.H)
                amp = rng.uniform(3, 18)
                period = rng.uniform(200, 900)
                xs = np.arange(0, self.W, 8)
                ys = (y + amp * np.sin(xs / period * 2 * np.pi + rng.uniform(0, 6))).astype(np.int32)
                shade = rng.uniform(70, 140) if noise >= 2 and rng.random() < 0.3 else rng.uniform(110, 160)
                pts = np.stack([xs, ys], 1).reshape(-1, 1, 2)
                cv2.polylines(img, [pts], False, (shade * 0.75, shade * 0.9, shade), int(rng.integers(1, 3)))
        if noise >= 1:
            img += rng.normal(0, 4 * noise, img.shape).astype(np.float32)
        img = np.clip(img, 0, 255).astype(np.uint8)

        # 矩形賽道（世界座標 px）
        L = TRACK_MARGIN_CM * ppc
        R = (TRACK_MARGIN_CM + TRACK_W_CM) * ppc
        T = TRACK_MARGIN_CM * ppc
        B = (TRACK_MARGIN_CM + TRACK_H_CM) * ppc
        self.marker_center = np.array([L + MARKER_POS * (R - L), B])
        half = MARKER_CM * ppc / 2 + 2 * ppc   # ArUco + 2 cm 白邊
        mx = self.marker_center[0]
        poly = np.array([[mx + half, B], [R, B], [R, T], [L, T], [L, B], [mx - half, B]], np.float64)
        self.path = np.array([[mx, B], [R, B], [R, T], [L, T], [L, B], [mx, B]], np.float64)

        # 整個賽道旋轉 tilt_deg（測試線不是完全水平時的表現）
        self.rot = cv2.getRotationMatrix2D((self.W / 2, self.H / 2), tilt_deg, 1.0)
        poly = self._rot(poly)
        self.path = self._rot(self.path)
        self.marker_center = self._rot(self.marker_center[None])[0]

        lw = max(2, int(round(LINE_W_CM * ppc)))
        cv2.polylines(img, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)], False, (35, 35, 35), lw, cv2.LINE_AA)

        # ArUco（含白邊）貼上去
        msize = int(round(MARKER_CM * ppc))
        border = int(round(2 * ppc))
        tag = make_marker_image(ARUCO_ID, msize)
        tag = cv2.copyMakeBorder(tag, border, border, border, border, cv2.BORDER_CONSTANT, value=255)
        tag = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)
        th, tw = tag.shape[:2]
        M = cv2.getRotationMatrix2D((tw / 2, th / 2), tilt_deg, 1.0)
        mask = cv2.warpAffine(np.full((th, tw), 255, np.uint8), M, (tw, th))
        tag = cv2.warpAffine(tag, M, (tw, th), borderValue=(255, 255, 255))
        cx, cy = self.marker_center
        x0, y0 = int(cx - tw / 2), int(cy - th / 2)
        roi = img[y0:y0 + th, x0:x0 + tw]
        roi[mask > 0] = tag[mask > 0]
        self.img = img

    def _rot(self, pts):
        pts = np.asarray(pts, np.float64)
        return (self.rot[:, :2] @ pts.T).T + self.rot[:, 2]

    def render_view(self, cam_xy):
        """回傳以 cam_xy（世界 px）為中心的 960x720 鏡頭畫面"""
        cx, cy = cam_xy
        M = np.float32([[1, 0, FRAME_W / 2 - cx], [0, 1, FRAME_H / 2 - cy]])
        return cv2.warpAffine(self.img, M, (FRAME_W, FRAME_H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(175, 200, 215))

    def cross_track_cm(self, p):
        """鏡頭中心到賽道最近距離（cm），用來評估追線品質"""
        best = 1e9
        for a, b in zip(self.path[:-1], self.path[1:]):
            ab, ap = b - a, p - a
            t = np.clip(np.dot(ap, ab) / np.dot(ab, ab), 0, 1)
            best = min(best, np.linalg.norm(ap - t * ab))
        return best / PX_PER_CM


# ==========================================
# 追線狀態機（lab10_rect.py 的 State 2 / 3 / 4）
# ==========================================
class Follower:
    def __init__(self):
        self.center_pid = SimplePID(CENTER_KP, 0.0, CENTER_KD, min_output=0,
                                    max_output=CENTER_MAX, deadband=CENTER_DEADBAND)
        self.x_pid = SimplePID(0.5, 0.0, 0.05, min_output=12, max_output=30)
        self.y_pid = SimplePID(0.75, 0.0, 0.05, min_output=15, max_output=30)
        self.use_fit = USE_FIT_LINE
        self.reset(0.0)

    def reset(self, now):
        self.current_state = 2
        self.move_dir = "RIGHT"
        self.track_start_time = now
        self.segment_start_time = now
        self.up_segment_duration = 6.5
        self.turn_counter = 0
        self.prev_turn_counter = 0
        self.lost_line_counter = 0
        self.target_reached_counter = 0
        self.turns = []
        self.left_start = False
        self.start_lost_frames = 0
        self.center_pid.reset(now)
        self.x_pid.reset(now)
        self.y_pid.reset(now)

    def switch_direction(self, new_dir, seg_elapsed, now, reason):
        self.center_pid.reset(now)
        if self.move_dir == "UP" and new_dir == "LEFT" and seg_elapsed >= 4.0:
            self.up_segment_duration = seg_elapsed
        print(f"[TURN >>>] ({reason}) {self.move_dir} -> {new_dir} | 本段耗時 {seg_elapsed:.2f}s | t={now - self.track_start_time:.1f}s")
        self.turns.append((round(now - self.track_start_time, 2), self.move_dir, new_dir, reason))
        self.move_dir = new_dir
        self.segment_start_time = now
        self.turn_counter = 0
        self.lost_line_counter = 0

    def step(self, view, now):
        """輸入鏡頭畫面，回傳 (lr_speed, up_speed, info)。view 會被畫上除錯圖層。"""
        gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detect_markers(gray)
        if ids is not None:
            aruco.drawDetectedMarkers(view, corners, ids)
        line_mask = preprocess_wall_line(view, corners, BLACK_THRESH, MORPH_KERNEL)
        active, active_names, ratios, bands, strip_err_x, strip_err_y = analyze_nine_grid_and_strips(line_mask, view)

        marker_px = None
        if ids is not None and ARUCO_ID in ids.flatten():
            i = list(ids.flatten()).index(ARUCO_ID)
            marker_px = corners[i][0].mean(axis=0)

        info = {"mask": line_mask, "active_names": active_names, "bands": bands,
                "err": 0.0, "center_out": 0, "ff": 0, "along": (0, 0), "fit": None, "text": ""}
        lr_speed, up_speed = 0, 0

        # ---------------- State 2：追線 ----------------
        if self.current_state == 2:
            elapsed = now - self.track_start_time
            seg_elapsed = now - self.segment_start_time
            min_seg_req = max(MIN_SEGMENT_TIME, self.up_segment_duration * 0.55) if self.move_dir == "DOWN" else MIN_SEGMENT_TIME
            can_turn = seg_elapsed >= min_seg_req

            # 終點判斷
            found_end = marker_px is not None
            if END_DETECT == "time":
                is_end = found_end and self.move_dir == "RIGHT" and elapsed > MIN_LEAVE_TIME
            else:
                if not found_end:
                    self.start_lost_frames += 1
                    if self.start_lost_frames >= LEAVE_FRAMES:
                        self.left_start = True
                is_end = found_end and self.left_start and len(self.turns) >= MIN_TURNS_BEFORE_END
            if is_end:
                print(f"[STATE 2 -> 3] 偵測到終點 ArUco ID {ARUCO_ID} (總飛行 {elapsed:.1f}s)")
                self.current_state = 3
                self.target_reached_counter = 0
                self.x_pid.reset(now)
                self.y_pid.reset(now)
                info["text"] = "S2 -> S3"
                return 0, 0, info

            fit = None
            if self.use_fit:
                fit = fit_line_offset_slope(line_mask, DIR_CONFIG[self.move_dir]["axis"] == "lr", view)
                info["fit"] = fit

            lr_speed, up_speed, active_err, center_out, ff, turn_cond, next_dir = follow_line_step(
                self.move_dir, bands, active, strip_err_x, strip_err_y, self.center_pid, now, fit)

            cfg = DIR_CONFIG[self.move_dir]
            along = cfg["sign"] * LINE_SPEED
            info["along"] = (along, 0) if cfg["axis"] == "lr" else (0, along)
            info.update(err=active_err, center_out=center_out, ff=ff)

            # 正常轉角偵測
            if can_turn and turn_cond:
                self.turn_counter += 1
                if self.turn_counter >= TURN_CONFIRM_FRAMES:
                    self.switch_direction(next_dir, seg_elapsed, now, "轉角偵測")
            else:
                self.turn_counter = 0
            self.prev_turn_counter = self.turn_counter

            # 衝過頭全空補轉
            if can_turn and len(active_names) == 0:
                self.lost_line_counter += 1
                if self.lost_line_counter >= LOST_CORNER_FRAMES:
                    self.switch_direction(next_dir, seg_elapsed, now, "飛過轉角全空補轉")
            else:
                self.lost_line_counter = 0

            info["text"] = (f"S2[{self.move_dir}] SegT {seg_elapsed:.1f}/{min_seg_req:.1f}s "
                            f"{'CAN' if can_turn else 'LOCK'} | Turn {self.turn_counter}/{TURN_CONFIRM_FRAMES} "
                            f"| T {elapsed:.1f}s")

        # ---------------- State 3：終點對齊 ----------------
        elif self.current_state == 3:
            if marker_px is not None:
                ex_cm = (marker_px[0] - FRAME_W / 2) / PX_PER_CM
                ey_cm = (FRAME_H / 2 - marker_px[1]) / PX_PER_CM
                lr_speed = self.x_pid.update(ex_cm, now)
                up_speed = self.y_pid.update(ey_cm, now)
                ok = abs(ex_cm) <= 12.0 and abs(ey_cm) <= 12.0
                self.target_reached_counter = self.target_reached_counter + 1 if ok else max(0, self.target_reached_counter - 1)
                info["text"] = f"S3[Align] X {ex_cm:+.0f}cm Y {ey_cm:+.0f}cm ({self.target_reached_counter}/{ARUCO_CONFIRM_FRAMES})"
                if self.target_reached_counter >= ARUCO_CONFIRM_FRAMES:
                    self.current_state = 4
                    print(f"[STATE 3 -> 4] 對齊終點，模擬降落完成！總時間 {now - self.track_start_time:.1f}s")
            else:
                cfg = DIR_CONFIG[self.move_dir]
                if cfg["axis"] == "lr":
                    lr_speed = cfg["sign"] * 12
                else:
                    up_speed = cfg["sign"] * 12
                info["text"] = f"S3: Searching ID {ARUCO_ID}, sliding {self.move_dir}"

        elif self.current_state == 4:
            info["text"] = "S4: LANDED - Track Complete!"

        return lr_speed, up_speed, info


# ==========================================
# 畫面疊加：箭頭、提示、小地圖
# ==========================================
def draw_arrow(img, vec, color, scale, label):
    cx, cy = FRAME_W // 2, FRAME_H // 2
    dx, dy = vec[0] * scale, -vec[1] * scale       # 畫面 y 向下，所以 up 取負
    if abs(dx) < 1 and abs(dy) < 1:
        return
    end = (int(cx + dx), int(cy + dy))
    cv2.arrowedLine(img, (cx, cy), end, (0, 0, 0), 9, tipLength=0.25)
    cv2.arrowedLine(img, (cx, cy), end, color, 5, tipLength=0.25)
    cv2.putText(img, label, (end[0] + 8, end[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def key_for(lr, up):
    keys = []
    if up > 0: keys.append("W")
    if up < 0: keys.append("S")
    if lr < 0: keys.append("A")
    if lr > 0: keys.append("D")
    return "+".join(keys) if keys else "-"


def overlay(view, info, follower, mode, fps_note=""):
    along = info["along"]
    cfg_axis = DIR_CONFIG[follower.move_dir]["axis"]
    corr = info["center_out"] + info["ff"]
    corr_vec = (0, corr) if cfg_axis == "lr" else (corr, 0)

    cv2.drawMarker(view, (FRAME_W // 2, FRAME_H // 2), (255, 255, 255), cv2.MARKER_CROSS, 30, 2)
    if follower.current_state == 2:
        draw_arrow(view, along, (60, 220, 60), 9, f"MOVE {follower.move_dir}")
        if corr != 0:
            draw_arrow(view, corr_vec, (0, 140, 255), 14, f"CORRECT {corr:+d}")

    cv2.rectangle(view, (0, 0), (FRAME_W, 100), (20, 20, 20), -1)
    cv2.putText(view, f"[{mode}] State {follower.current_state} | Dir {follower.move_dir} | "
                f"Center: {'FIT LINE' if follower.use_fit else 'CENTROID'} {fps_note}",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 0), 2)
    cv2.putText(view, info["text"], (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
    fit_txt = ""
    if info["fit"] is not None:
        ok, _, _, ang = info["fit"]
        fit_txt = f" | Fit {'OK' if ok else 'NG'} {ang:+.1f}deg"
    cv2.putText(view, f"Err {info['err']:+.0f}px -> PID {info['center_out']:+d} FF {info['ff']:+d}"
                f" | Grid {','.join(info['active_names'])}{fit_txt}",
                (12, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)

    if follower.current_state == 2:
        hint = f"HINT: hold {key_for(*along)} to move"
        if corr != 0:
            hint += f", tap {key_for(*corr_vec)} to correct"
        cv2.rectangle(view, (0, FRAME_H - 44), (FRAME_W, FRAME_H), (20, 20, 20), -1)
        cv2.putText(view, hint, (12, FRAME_H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 140, 255), 2)


def make_minimap(world, cam, trail, width=480):
    s = width / world.W
    mm = cv2.resize(world.img, (width, int(world.H * s)), interpolation=cv2.INTER_AREA)
    if len(trail) > 1:
        pts = (np.array(trail) * s).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mm, [pts], False, (0, 0, 255), 2)
    x, y = cam
    cv2.rectangle(mm, (int((x - FRAME_W / 2) * s), int((y - FRAME_H / 2) * s)),
                  (int((x + FRAME_W / 2) * s), int((y + FRAME_H / 2) * s)), (255, 120, 0), 2)
    cv2.circle(mm, (int(x * s), int(y * s)), 4, (0, 0, 255), -1)
    return mm


def compose(view, mask, minimap):
    panel_w = minimap.shape[1]
    mask_small = cv2.resize(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), (panel_w, int(panel_w * FRAME_H / FRAME_W)))
    panel = np.full((FRAME_H, panel_w, 3), 30, np.uint8)
    panel[:minimap.shape[0]] = minimap
    y = minimap.shape[0] + 10
    cv2.putText(panel, "Binary mask", (8, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    h = min(mask_small.shape[0], FRAME_H - y - 28)
    panel[y + 28:y + 28 + h] = mask_small[:h]
    return np.hstack([view, panel])


# ==========================================
# 主程式
# ==========================================
def main():
    global MANUAL_STEP_CM
    ap = argparse.ArgumentParser(description="Lab10 追線演算法模擬器")
    ap.add_argument("--auto", action="store_true", help="一開始就用自動模式")
    ap.add_argument("--headless", action="store_true", help="不開視窗，自動跑完並輸出影片與報告")
    ap.add_argument("--out", default="sim_run.mp4", help="headless 輸出影片檔名")
    ap.add_argument("--max-time", type=float, default=120.0, help="headless 最長模擬秒數")
    ap.add_argument("--noise", type=int, default=1, choices=[0, 1, 2], help="牆面木紋雜訊程度")
    ap.add_argument("--tilt", type=float, default=0.0, help="整個賽道旋轉角度（度）")
    ap.add_argument("--fit", action="store_true", help="置中改用擬合直線")
    ap.add_argument("--end", choices=["time", "leave"], default=END_DETECT, help="終點判斷方式")
    ap.add_argument("--start-offset", type=float, nargs=2, default=(0.0, 0.0), metavar=("DX_CM", "DY_CM"),
                    help="起點偏移（cm，+x 右、+y 上），測試置中能力")
    ap.add_argument("--line-width", type=float, default=LINE_W_CM, help="黑線寬度（cm）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    globals()["END_DETECT"] = args.end
    globals()["LINE_W_CM"] = args.line_width
    world = World(noise=args.noise, tilt_deg=args.tilt, seed=args.seed)
    start = world.marker_center + np.array([args.start_offset[0], -args.start_offset[1]]) * PX_PER_CM

    follower = Follower()
    follower.use_fit = args.fit or USE_FIT_LINE

    cam = start.copy()
    vel = np.zeros(2)            # 世界 px/s
    sim_now = 0.0
    follower.reset(sim_now)
    trail = [tuple(cam)]
    auto = args.auto or args.headless
    paused = False
    xte_log = []

    writer = None
    if args.headless:
        print(f"[HEADLESS] 自動模擬中... 終點判斷={END_DETECT} 置中={'擬合直線' if follower.use_fit else '質心'} "
              f"noise={args.noise} tilt={args.tilt}°")
    else:
        cv2.namedWindow("Lab10 Sim", cv2.WINDOW_NORMAL)

    last_real = time.time()
    frames_after_land = 0
    while True:
        # ---- 時間 ----
        if auto:
            dt = 0.0 if paused else FIXED_DT
        else:
            real = time.time()
            dt = min(0.2, real - last_real)
            last_real = real
        sim_now += dt

        # ---- 演算法 ----
        view = world.render_view(cam)
        lr, up, info = follower.step(view, sim_now)

        # ---- 自動模式：RC 指令 -> 鏡頭移動（一階慣性）----
        if auto and not paused and follower.current_state < 4:
            target = np.array([lr, -up], np.float64) * RC_TO_CMS * PX_PER_CM
            a = 1.0 - math.exp(-dt / VEL_TAU)
            vel += (target - vel) * a
            cam = cam + vel * dt
            trail.append(tuple(cam))
            if follower.current_state == 2:
                xte_log.append(world.cross_track_cm(cam))
        elif follower.current_state >= 4:
            vel[:] = 0

        overlay(view, info, follower, "AUTO" if auto else "MANUAL",
                "(PAUSED)" if paused else "")
        frame = compose(view, info["mask"], make_minimap(world, cam, trail))

        # ---- 輸出 ----
        if args.headless:
            if writer is None:
                small = (frame.shape[1] * 2 // 3 // 2 * 2, frame.shape[0] * 2 // 3 // 2 * 2)
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 30, small)
            writer.write(cv2.resize(frame, small, interpolation=cv2.INTER_AREA))
            if follower.current_state >= 4:
                frames_after_land += 1
            if frames_after_land > 45 or sim_now > args.max_time:
                break
            continue

        cv2.imshow("Lab10 Sim", frame)
        key = cv2.waitKey(1 if auto else 30) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            auto = not auto
            vel[:] = 0
            last_real = time.time()
            print(f"[MODE] {'自動' if auto else '手動'}")
        elif key == ord("f"):
            follower.use_fit = not follower.use_fit
            print(f"[MODE] 置中改用 {'擬合直線' if follower.use_fit else '帶狀質心'}")
        elif key == ord("p"):
            paused = not paused
        elif key == ord("r"):
            cam = start.copy()
            vel[:] = 0
            trail = [tuple(cam)]
            xte_log = []
            follower.reset(sim_now)
            print("[RESET] 回到起點")
        elif key in (ord("+"), ord("=")):
            MANUAL_STEP_CM = min(20.0, MANUAL_STEP_CM + 1)
            print(f"[STEP] 手動步距 {MANUAL_STEP_CM:.0f} cm")
        elif key in (ord("-"), ord("_")):
            MANUAL_STEP_CM = max(1.0, MANUAL_STEP_CM - 1)
            print(f"[STEP] 手動步距 {MANUAL_STEP_CM:.0f} cm")
        elif not auto and key in (ord("w"), ord("a"), ord("s"), ord("d")):
            step = MANUAL_STEP_CM * PX_PER_CM
            move = {"w": (0, -step), "s": (0, step), "a": (-step, 0), "d": (step, 0)}[chr(key)]
            cam = cam + np.array(move)
            trail.append(tuple(cam))

    # ---- 報告 ----
    if writer is not None:
        writer.release()
    if not args.headless:
        cv2.destroyAllWindows()

    print("\n" + "=" * 60)
    print("模擬結果")
    print("=" * 60)
    print(f"最終狀態      : S{follower.current_state} {'(完成)' if follower.current_state >= 4 else '(未完成)'}")
    print(f"模擬時間      : {sim_now:.1f} s")
    print(f"轉彎紀錄      :")
    for t, a, b, why in follower.turns:
        print(f"   t={t:6.2f}s  {a:>5} -> {b:<5} ({why})")
    if xte_log:
        arr = np.array(xte_log)
        print(f"偏離黑線距離  : 平均 {arr.mean():.1f} cm | 最大 {arr.max():.1f} cm | 95% {np.percentile(arr, 95):.1f} cm")
    expected = ["UP", "LEFT", "DOWN", "RIGHT"]
    got = [b for _, _, b, _ in follower.turns]
    print(f"轉彎順序正確  : {'是' if got[:4] == expected and len(got) == 4 else '否'} ({' -> '.join(got) or '無'})")
    if args.headless:
        print(f"影片          : {args.out}")


if __name__ == "__main__":
    main()