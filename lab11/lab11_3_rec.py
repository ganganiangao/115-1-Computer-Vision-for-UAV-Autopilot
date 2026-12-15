"""Lab11 v3 + 飛行除錯錄影版 (另建新檔，保留 lab11_2_rec.py 不覆蓋)

針對 debug_logs/run_lab11_v2_20261215_210151 實飛問題之完整修正版（詳見 fix.md）：
1. 消除左右劇烈震盪（垂直下降段 23 秒震盪 12+ 輪）：
   - 強阻尼法向 PD（KP: 0.42 -> 0.22, KD: 0.04 -> 0.18, CorrLimit: 18 -> 11, Deadband: 4px）
   - 提高 CENTER_ONLY_OFFSET (42 -> 65px) 並改為連續降速邊走邊修，消除 Bang-Bang 惡性循環
   - 新增「線寬感知前後距離保護 + 自適應增益縮放」，防止長程飛行漂近牆壁導致等效增益倍增
2. 消除右折尖角 (>) 誤判為三岔口並刪除主線導致卡死 18.9 秒：
   - 提高 SPUR_LENGTH (12 -> 24px) 並實作「非邊界端點迭代剪枝」，乾淨剪除膠帶突刺與木板縫毛刺
   - choose_fork() 強制三臂弧長 >= MIN_FORK_ARM_LEN (26px，邊界截斷臂除外) 且收緊容許角至 24°
   - 依實拍修正 PEAK -> DOWN 角度為 (30, 90, 150)
   - 新增急轉角備援重鎖，防止 >140° 尖角永久失線
3. 加快 State 1 / State 3 ArUco 3D 對齊（解決起點卡 30 秒問題）：
   - 提高 ArUco PID 最小驅動輸出 (6 -> 8~9) 並增加微分阻尼 (kd=0.12)

快捷鍵：
  [1] 起飛  [2] 降落  [3] 急停鎖定懸停  [g] 恢復自動  [t] 地面模擬(Dry-Run)
  [k] 暫停/恢復錄影  [r] 重置狀態  [n/b] 手動切換狀態  [5] 查高度/ToF/Yaw  [6] 查電量  [ESC] 同步急降
  [w/s/a/d/x/z/c/v] 手動微調飛行
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations
import logging
import math
import os
import threading
import time
from typing import Optional

import cv2
import cv2.aruco as aruco
import numpy as np
from djitellopy import Tello
from debug_recorder import DebugRecorder

logging.getLogger("djitellopy").setLevel(logging.WARNING)

# ==========================================
# 參數區（Lab11 v3：強阻尼防震盪 + 剪枝防偽岔口 + 線寬距離保護）
# ==========================================
START_ARUCO_ID = 2           # 起點 ArUco ID
END_ARUCO_ID = 4             # 終點 ArUco ID
MARKER_LENGTH = 15.0         # ArUco 實際邊長 (cm)
WALL_TARGET_DIST = 95.0      # 起飛/降落對準牆上 ArUco 的目標距離 (cm)
MIN_LAND_DIST = 55.0         # 降落時離牆最小安全距離 (cm)
MIN_SAFE_TOF_CM = 35         # 下降防撞地板 ToF 最低安全高度 (cm)
MAX_SAFE_HEIGHT_CM = 260     # 防撞天花板高度上限 (cm)

BLACK_THRESH = 63            # 現場實測二值化門檻 (設 0 可切回 Otsu 自動)
MORPH_KERNEL = 7             # 現場實測侵蝕/膨脹核大小
ARUCO_PAD_PCT = 35           # ArUco 遮罩外擴比例 (% of marker size)

# 骨架追蹤縮圖參數 (960x720 -> 384x288)
WORK_HEIGHT = 288
MIN_BLOB_AREA_WORK = 80      # 濾除縮圖中面積小於此值的木紋/雜訊斑點
LOOKAHEAD = 22               # 沿中心線前視距離 (縮圖 px)
MATCH_OFFSETS = np.array([-36, -20, -10, 0, 10, 20, 36])
MAX_SHIFT = 48               # 兩幀間允許位移
MAX_OFFSET = 95              # 允許偏離畫面中心距離 (縮圖 px)
MATCH_ERR_MAX = 26.0         # 波形比對容許誤差
FALLBACK_ANGLE_DEG = 75.0    # 一般方向重鎖最大允許夾角 (度)
SHARP_CORNER_LOST_FRAMES = 6 # 失線超過此幀數時啟用尖角連續性備援重鎖

# 偏移分級門檻（取消 42px 頻繁急停重置 PID 的 Bang-Bang 震盪）
CENTER_ONLY_OFFSET = 65      # 偏移超過此值 (縮圖 px) 才暫停推進先拉回 (原 42 -> 65)
SLOW_OFFSET_THRESH = 28      # 偏移超過此值才降速 (原 24 -> 28)

# 巡航與強阻尼法向置中 PD 參數
CRUISE_RC = 18               # 巡航主速度 (Tuning 視窗可調 CruiseSpd)
SLOW_RC = 13                 # 彎道 / 岔路 / 偏線時減速
MIN_MOVE_RC = 11             # 移動模式總速度向量下限，克服 Tello 靜摩擦死區
UP_BOOST_RC = 3              # 向上爬升 (UD > 0) 重力補償 (原 2 -> 3，改善斜線爬升往左下飄)
LINE_KP = 0.22               # 降低法向比例增益避免超調震盪 (原 0.42 -> 0.22)
LINE_KI = 0.0
LINE_KD = 0.18               # 大幅提高微分阻尼，提前煞住 Tello 橫移慣性 (原 0.04 -> 0.18)
CROSS_DEADBAND = 4.0         # 線中心 ±4px 法向死區，減少微小抖動
CORRECTION_LIMIT = 11        # 法向置中最大 RC (原 18 -> 11，避免甩飛到對面)
MAX_TOTAL_RC = 26            # 單軸總速度上限

# 線寬感知距離保護參數（State 2 防止漂近牆壁導致等效像素增益倍增）
LINE_WIDTH_DEFAULT_PX = 10.0 # 若 State 1 結束未測得基準線寬時的預設值 (縮圖 px)
LINE_WIDTH_NEAR_RATIO = 1.28 # 線寬 > 基準 * 1.28 (約離牆 < 74cm) 時微幅後退
LINE_WIDTH_VERY_NEAR = 1.45  # 線寬 > 基準 * 1.45 (約離牆 < 65cm) 時加強後退
LINE_WIDTH_FAR_RATIO = 0.75  # 線寬 < 基準 * 0.75 (約離牆 > 126cm) 時微幅前進

# 骨架與三岔口判別參數（剪除尖角突刺與木板縫毛刺）
SPUR_LENGTH = 24             # 忽略非邊界端點的短毛刺/突刺 (原 12 -> 24)
MIN_BORDER_SPUR = 10         # 即使在畫面邊界，短於此長度的細線化毛刺仍一律剪除
MIN_FORK_ARM_LEN = 26.0      # 真三岔口三條臂弧長下限 (非邊界截斷臂)
BORDER_MARGIN_PX = 4         # 判定是否被畫面邊界截斷的邊緣容差 (縮圖 px)
ARM_PROBE = 28               # 沿三岔點各臂取樣計算角度
FORK_DISTANCE = 36           # 接近岔點後先確認出口，通過後解除鎖定
FORK_FRAMES = 2              # 岔路確認幀數
FORK_TOLERANCE = 24.0        # 收緊每條臂容許角差 (原 30 -> 24 度，防尖角誤撞 RIGHT->UP-LEFT)

# 狀態確認與安全參數
YAW_HOLD_KP = 1.5
ALIGN_CONFIRM_FRAMES = 8     # State 1 起點對齊確認幀數 (~0.27s)
LAND_CONFIRM_FRAMES = 8      # State 3 終點對齊確認幀數 (~0.27s)
MIN_TRACK_TIME_S = 1.5       # 離開起點後至少追線幾秒才允許切入終點降落
END_CAPTURE_XY_CM = 30.0     # 終點 ID 4 進入畫面中心 ±30 cm 範圍即可接手降落
END_CONFIRM_FRAMES = 3
LOST_LINE_RECOVER_FRAMES = 50

FRAME_TIMEOUT = 0.35
MAX_PROCESS_HZ = 35.0
MANUAL_CMD_HOLD_S = 0.18
DEBUG_LOG_INTERVAL = 0.35
HOVER = (0, 0, 0, 0)

# 影像座標右 0°、下 90°、左 180°、上 -90°。三個數字都是「從岔點向外看」
# 的角度，依序為：來路、選用出口、不選的支線。
FORK_ARMS = {
    "BASE -> LEFT": (-90, 180, 0),          # 向下到中央底部，左轉
    "RIGHT -> UP-LEFT": (0, -125, 180),     # 沿底線向左，取左上斜線 (實拍約 0, -128, 180)
    "LEFT -> STRAIGHT": (0, 180, -50),      # 繼續向左，略過右上斜線
    "PEAK -> DOWN": (30, 90, 150),          # 依實拍 F:2418 校正 (原 40, 90, 135 -> 30, 90, 150)
}

# ==========================================
# 全域狀態變數
# ==========================================
is_flying = False
is_busy_cmd = False
dry_run = False              # 按 [t] 切換地面模擬模式
manual_hold = False          # 按 [3] 急停鎖定懸停；按 [g] 恢復自動控制
recording_on = True          # 按 [k] 暫停/恢復除錯錄影
manual_cmd_until = 0.0

current_state = 0            # 0:尋起點ID2 1:對齊起點ID2 2:骨架追線 3:對齊終點ID4 4:降落完成
track_start_time = 0.0
target_reached_counter = 0
end_detect_counter = 0
wall_yaw = 0.0

last_s3_x_err = 0.0
last_s3_y_err = 0.0
s3_lost_frames = 0

ref_line_width = LINE_WIDTH_DEFAULT_PX
smooth_line_width = LINE_WIDTH_DEFAULT_PX


# ==========================================
# 資料結構與 PID 控制器
# ==========================================
@dataclass
class Marker2D:
    center: np.ndarray
    size: float


@dataclass
class Plan:
    status: str
    rc: tuple = HOVER
    path: Optional[np.ndarray] = None
    anchor: Optional[np.ndarray] = None
    target: Optional[np.ndarray] = None
    land: bool = False
    junction: Optional[np.ndarray] = None
    cross_error: float = 0.0
    correction: float = 0.0


@dataclass
class Track:
    points: np.ndarray
    forks: list                 # (路徑索引, 出口名稱)
    blocked_start: bool = False
    blocked_end: bool = False


class SimplePID:
    """ArUco 3D 對齊 PID。"""
    def __init__(self, kp, ki, kd, min_output=0, max_output=25, deadband=3.0, integral_limit=50.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.min_output = min_output
        self.max_output = max_output
        self.deadband = deadband
        self.integral_limit = integral_limit
        self.prev_error = None
        self.integral = 0.0
        self.prev_time = None

    def reset(self):
        self.prev_error = None
        self.integral = 0.0
        self.prev_time = None

    def update(self, error, custom_max=None):
        current_time = time.time()
        if self.prev_time is None or self.prev_error is None:
            dt = 0.033
            derivative = 0.0
        else:
            raw_dt = current_time - self.prev_time
            if raw_dt > 0.5 or raw_dt <= 0.0:
                dt = 0.033
                derivative = 0.0
            else:
                dt = max(0.005, raw_dt)
                derivative = (error - self.prev_error) / dt

        self.prev_error = error
        self.prev_time = current_time

        if abs(error) <= self.deadband:
            return 0

        if self.ki != 0.0:
            self.integral = max(
                -self.integral_limit,
                min(self.integral_limit, self.integral + error * dt),
            )
        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)

        if self.min_output > 0:
            if 0 < output < self.min_output:
                output = self.min_output
            elif -self.min_output < output < 0:
                output = -self.min_output

        max_lim = custom_max if custom_max is not None else self.max_output
        return int(max(-max_lim, min(max_lim, round(output))))


class CrossTrackPID:
    """強阻尼法向控制器：P 項具平順死區，D 項用原始誤差低通微分以在過中線時持續煞車。"""
    def __init__(self):
        self.gains = (LINE_KP, LINE_KI, LINE_KD)
        self.reset()

    def reset(self):
        self.last_time = None
        self.last_normal = None
        self.last_error = self.integral = self.rate = 0.0

    def update(self, error, normal, now):
        kp, ki, kd = self.gains
        if self.last_time is not None:
            dt = now - self.last_time
            if not 0 < dt < FRAME_TIMEOUT or np.dot(self.last_normal, normal) < 0.75:
                self.reset()
            else:
                rate = (error - self.last_error) / max(dt, 0.01)
                self.rate += dt / (0.08 + dt) * (rate - self.rate)
                if ki > 0:
                    candidate = np.clip(self.integral + error * dt, -30, 30)
                    output = kp * error + ki * candidate + kd * self.rate
                    if abs(output) <= CORRECTION_LIMIT or output * error < 0:
                        self.integral = candidate
        self.last_time, self.last_error, self.last_normal = now, error, normal

        if abs(error) <= CROSS_DEADBAND:
            p_err = 0.0
        else:
            p_err = math.copysign(abs(error) - CROSS_DEADBAND, error)

        output = kp * p_err + ki * self.integral + kd * self.rate
        return float(np.clip(output, -CORRECTION_LIMIT, CORRECTION_LIMIT))


# ==========================================
# 通用工具函式與 ArUco
# ==========================================
def safe_get(func, default=0):
    try:
        return func()
    except Exception:
        return default


def make_aruco_params():
    if hasattr(aruco, "DetectorParameters_create"):
        return aruco.DetectorParameters_create()
    return aruco.DetectorParameters()


def draw_aruco_axis(frame, intrinsic, distortion, rvec, tvec, length=10):
    if hasattr(aruco, "drawAxis"):
        aruco.drawAxis(frame, intrinsic, distortion, rvec, tvec, length)
    elif hasattr(cv2, "drawFrameAxes"):
        cv2.drawFrameAxes(frame, intrinsic, distortion, rvec, tvec, length)


def load_calibration():
    candidates = [
        "calibration_result.xml",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration_result.xml"),
    ]
    for path in candidates:
        if os.path.exists(path):
            fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
            intrinsic = fs.getNode("intrinsic").mat()
            distortion = fs.getNode("distortion").mat()
            fs.release()
            if intrinsic is not None and distortion is not None:
                print(f"[INFO] Loaded camera calibration from: {path}")
                return intrinsic, distortion
    return None, None


def get_marker_pose(corners, ids, target_id, marker_length, intrinsic, distortion):
    """精準篩選 target_id 並計算 3D (x_err, y_err, dist, yaw_deg)。"""
    if ids is None or len(corners) == 0:
        return False, None, None, 0.0, 0.0, 0.0, 0.0
    flat_ids = ids.flatten()
    matches = np.where(flat_ids == target_id)[0]
    if len(matches) == 0:
        return False, None, None, 0.0, 0.0, 0.0, 0.0

    idx = int(matches[0])
    rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
        [corners[idx]], marker_length, intrinsic, distortion
    )
    rvec, tvec = rvecs[0][0], tvecs[0][0]
    x_err, y_err, dist = float(tvec[0]), float(-tvec[1]), float(tvec[2])

    R, _ = cv2.Rodrigues(rvec)
    Z_prime = np.dot(R, np.array([0.0, 0.0, 1.0]))
    yaw_deg = math.degrees(math.atan2(Z_prime[0], Z_prime[2]))
    return True, rvec, tvec, x_err, y_err, dist, yaw_deg


def extract_markers_2d(corners, ids, scale):
    """整理 2D 縮圖座標下的所有 ArUco Marker 位置與邊長。"""
    markers = {}
    if ids is None or len(corners) == 0:
        return markers
    for number, quad in zip(ids.ravel(), corners):
        pts = quad.reshape(4, 2)
        center = pts.mean(axis=0)
        side = np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1).mean()
        markers[int(number)] = Marker2D(center * scale, float(side * scale))
    return markers


def preprocess_wall_line(gray, corners, thresh_val, morph_size, adapt_mode=0, aruco_pad_pct=ARUCO_PAD_PCT):
    """全解析度二值化與形態學降噪，並依比例遮罩 ArUco + 周圍固定膠帶。"""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    if adapt_mode == 1:
        adapt = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 61, 22
        )
        gate_t = 108 if thresh_val == 0 else min(255, thresh_val + 45)
        _, dark_gate = cv2.threshold(blur, gate_t, 255, cv2.THRESH_BINARY_INV)
        mask = cv2.bitwise_and(adapt, dark_gate)
    elif thresh_val == 0:
        otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        t_auto = min(otsu, 0.68 * float(blur.mean()))
        _, mask = cv2.threshold(blur, t_auto, 255, cv2.THRESH_BINARY_INV)
    else:
        _, mask = cv2.threshold(blur, thresh_val, 255, cv2.THRESH_BINARY_INV)

    if corners is not None:
        pad_ratio = max(0.05, aruco_pad_pct / 100.0)
        for c in corners:
            pts = c[0].astype(np.int32)
            x, y, w, h = cv2.boundingRect(pts)
            pad = max(15, int(round(max(w, h) * pad_ratio)))
            cv2.rectangle(
                mask,
                (max(0, x - pad), max(0, y - pad)),
                (min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)),
                0,
                -1,
            )

    k = max(3, morph_size | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
    return mask


def make_work_mask(full_mask):
    """縮放至 WORK_HEIGHT 並濾除小面積木紋/雜訊斑點。"""
    scale = WORK_HEIGHT / float(full_mask.shape[0])
    work_w = round(full_mask.shape[1] * scale)
    small = cv2.resize(full_mask, (work_w, WORK_HEIGHT), interpolation=cv2.INTER_NEAREST)
    _, small = cv2.threshold(small, 127, 255, cv2.THRESH_BINARY)

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(small, connectivity=8)
    clean = np.zeros_like(small)
    for lbl in range(1, n_cc):
        if stats[lbl, cv2.CC_STAT_AREA] >= MIN_BLOB_AREA_WORK:
            clean[labels == lbl] = 255
    return clean, scale


def estimate_line_width(work_mask, anchor=None):
    """用 distanceTransform 量測黑線在 anchor 附近（或整體骨架中位數）的像素寬度。"""
    if cv2.countNonZero(work_mask) < 40:
        return None
    dist_map = cv2.distanceTransform(work_mask, cv2.DIST_L2, 5)
    h, w = work_mask.shape[:2]
    if anchor is not None:
        cx, cy = int(round(anchor[0])), int(round(anchor[1]))
        x0, x1 = max(0, cx - 18), min(w, cx + 19)
        y0, y1 = max(0, cy - 18), min(h, cy + 19)
        patch = dist_map[y0:y1, x0:x1]
        vals = patch[patch > 1.5]
        if len(vals) >= 8:
            # 取區域前 85 百分位半寬 * 2，穩定代表該處膠帶寬度
            return float(np.percentile(vals, 85) * 2.0)
    vals = dist_map[dist_map > 1.5]
    if len(vals) < 12:
        return None
    return float(np.percentile(vals, 85) * 2.0)


# ==========================================
# Astra 核心：骨架圖 + 端點剪枝 + 嚴格岔路判別 + 強韌中心線追蹤
# ==========================================
def is_near_border(pt, mask_shape, margin=BORDER_MARGIN_PX):
    h, w = mask_shape[:2]
    return (
        pt[0] <= margin or pt[0] >= w - 1 - margin
        or pt[1] <= margin or pt[1] >= h - 1 - margin
    )


def thin_binary(padded):
    """優先使用 cv2.ximgproc.thinning (GUOHALL)；若環境無 contrib 則改用純 OpenCV 骨架化。"""
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        return cv2.ximgproc.thinning(padded, thinningType=cv2.ximgproc.THINNING_GUOHALL)

    img = padded.copy()
    skel = np.zeros_like(img)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(img, elem)
        temp = cv2.dilate(eroded, elem)
        temp = cv2.subtract(img, temp)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
        if cv2.countNonZero(img) == 0:
            break
    return skel


def skeleton_edges(mask):
    """將骨架拆成端點／岔點間的線段，並對非邊界短毛刺做迭代剪枝。"""
    edges, arms = {}, defaultdict(list)
    if not 0 < cv2.countNonZero(mask) < 0.45 * mask.size:
        return edges, arms
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    sk = thin_binary(padded)
    w = sk.shape[1]
    pixels = set(np.flatnonzero(sk).tolist())
    neighbors = {}
    for p in pixels:
        adjacent = [p + d for d in (-1, 1, -w, w) if p + d in pixels]
        for dx, dy in ((-1, -w), (1, -w), (-1, w), (1, w)):
            if p + dx + dy in pixels and p + dx not in pixels and p + dy not in pixels:
                adjacent.append(p + dx + dy)
        neighbors[p] = adjacent

    nodes = [p for p in pixels if len(neighbors[p]) != 2]
    hubs = np.zeros_like(sk)
    for p in nodes:
        if len(neighbors[p]) >= 3:
            hubs.flat[p] = 255
    _, labels = cv2.connectedComponents(cv2.dilate(hubs, np.ones((7, 7), np.uint8)))
    node = {p: int(labels.flat[p]) if hubs.flat[p] else -p for p in nodes}
    seen = set()
    edge_endpoints = {}
    for start in nodes:
        for nxt in neighbors[start]:
            if (start, nxt) in seen:
                continue
            chain = [start, nxt]
            while chain[-1] not in node:
                a, b = neighbors[chain[-1]]
                chain.append(b if a == chain[-2] else a)
            end = chain[-1]
            seen.add((end, chain[-2]))
            src, dst = node[start], node[end]
            line = np.array([(p % w - 1, p // w - 1) for p in chain], np.float32)
            # 略過短小封閉迴圈
            if src == dst and len(chain) < SPUR_LENGTH:
                continue
            # 剪除短毛刺：< MIN_BORDER_SPUR 一律剪除；< SPUR_LENGTH 且端點不在邊界也剪除
            if len(chain) < MIN_BORDER_SPUR and (src < 0 or dst < 0):
                continue
            if len(chain) < SPUR_LENGTH:
                if src < 0 and not is_near_border(line[0], mask.shape):
                    continue
                if dst < 0 and not is_near_border(line[-1], mask.shape):
                    continue
            key = len(edges) // 2 + 1
            edges[key], edges[-key] = line, line[::-1]
            arms[src].append(key)
            arms[dst].append(-key)
            edge_endpoints[key] = (src, dst)
            edge_endpoints[-key] = (dst, src)

    # 迭代剪枝：若某條短邊連到度數=1 的內部節點，也一併剪除
    changed = True
    while changed:
        changed = False
        for k in list(edges.keys()):
            if k <= 0 or k not in edges:
                continue
            src, dst = edge_endpoints[k]
            line = edges[k]
            if len(line) >= SPUR_LENGTH:
                continue
            src_leaf = (len(arms[src]) == 1) and (len(line) < MIN_BORDER_SPUR or not is_near_border(line[0], mask.shape))
            dst_leaf = (len(arms[dst]) == 1) and (len(line) < MIN_BORDER_SPUR or not is_near_border(line[-1], mask.shape))
            if src_leaf or dst_leaf:
                edges.pop(k, None)
                edges.pop(-k, None)
                if k in arms[src]:
                    arms[src].remove(k)
                if -k in arms[dst]:
                    arms[dst].remove(-k)
                changed = True

    return edges, arms


def choose_fork(edges, arms, mask_shape):
    """用三條實測出射角與臂長辨別真路口。短毛刺、角度不足或兩種解讀太相似時不猜。"""
    if len(arms) != 3:
        return None
    angles = {}
    for arm in arms:
        line = edges[arm]
        arc_len = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
        # 非畫面邊界截斷的臂，弧長必須 >= MIN_FORK_ARM_LEN，杜絕尖角突刺/木板縫偽裝成三岔口
        if arc_len < MIN_FORK_ARM_LEN and not is_near_border(line[-1], mask_shape):
            return None
        delta = line[min(ARM_PROBE, len(line) - 1)] - line[0]
        if np.linalg.norm(delta) < 10.0:
            return None
        angles[arm] = np.degrees(np.arctan2(delta[1], delta[0]))

    candidates = []
    for order in permutations(arms):
        observed = np.array([angles[k] for k in order])
        for name, expected in FORK_ARMS.items():
            diff = np.abs((observed - expected + 180) % 360 - 180)
            if diff.max() <= FORK_TOLERANCE:
                candidates.append((float(np.linalg.norm(diff)), name, order))
    candidates.sort()
    if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 5):
        return None
    _, name, (entry, exit_arm, unused) = candidates[0]
    return name, entry, exit_arm, unused


def resample(line):
    """平滑細線化的像素鋸齒，重新取樣成沿膠帶每約一像素一點。"""
    points = cv2.approxPolyDP(line, 1.6, False).reshape(-1, 2)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc = np.r_[0, np.cumsum(lengths)]
    s = np.linspace(0, arc[-1], max(2, round(float(arc[-1])) + 1))
    return np.column_stack([np.interp(s, arc, axis) for axis in points.T])


def centerlines(mask):
    """只接上允許的進出臂。剪枝後剩 2 臂的點自動還原成正常轉角，未知真路口才截斷。"""
    edges, nodes = skeleton_edges(mask)
    links, decisions = {}, {}
    rejected, blocked = set(), set()
    for node, arms in nodes.items():
        if node < 0 or len(arms) < 2:
            continue
        joint = np.mean([edges[arm][0] for arm in arms], axis=0)
        for arm in arms:
            edges[arm][0] = joint
        if len(arms) == 2:
            a, b = arms
            links[-a], links[-b] = b, a
            continue
        choice = choose_fork(edges, arms, mask.shape)
        if choice is None:
            blocked.update(-arm for arm in arms)
            continue
        name, entry, exit_arm, unused = choice
        links[-entry] = exit_arm
        decisions[-entry] = name
        rejected.update((entry, -exit_arm, unused, -unused))

    starts = set(edges) - set(links.values()) - rejected
    tracks = []
    for edge in starts:
        parts, forks, visited = [], [], set()
        count = 0
        blocked_start = -edge in blocked
        while edge not in visited and edge not in rejected:
            visited.add(edge)
            part = resample(edges[edge])
            if parts:
                part = part[1:]
            parts.append(part)
            count += len(part)
            if edge in decisions:
                forks.append((count - 1, decisions[edge]))
            if edge not in links:
                if count >= LOOKAHEAD:
                    tracks.append(Track(np.vstack(parts), forks, blocked_start, edge in blocked))
                break
            edge = links[edge]
    return tracks


def entry_path(tracks, marker, center):
    """從起點 ID 2 接上賽道：放寬外擴遮罩間距，優先找上方往上走，其次找左方往左走。"""
    if not tracks:
        return None

    if marker is not None:
        best, distance = None, float("inf")
        for track in tracks:
            path = track.points
            dx, dy = path[0] - marker.center
            gap = -dy - marker.size / 2.0
            if track.blocked_start:
                continue
            if abs(dx) <= 1.35 * marker.size and -0.25 * marker.size <= gap <= 2.6 * marker.size:
                probe = path[min(14, len(path) - 1)] - path[0]
                if probe[1] < -3.0 or probe[0] < -4.0:
                    d = float(np.hypot(dx, max(0.0, gap)))
                    if d < distance:
                        best, distance = track, d
        if best is not None:
            return best

        best, distance = None, float("inf")
        for track in tracks:
            path = track.points
            if track.blocked_start:
                continue
            v_start = path[0] - marker.center
            dist_m = float(np.linalg.norm(v_start))
            if dist_m > 3.2 * marker.size:
                continue
            probe = path[min(14, len(path) - 1)] - path[0]
            if float(np.dot(probe, v_start)) > -2.0:
                if dist_m < distance:
                    best, distance = track, dist_m
        if best is not None:
            return best

    best, best_score = None, float("inf")
    for track in tracks:
        path = track.points
        dists = np.linalg.norm(path - center, axis=1)
        idx = int(dists.argmin())
        min_d = float(dists[idx])
        if min_d > 130.0:
            continue
        p_next = path[min(len(path) - 1, idx + 14)] - path[idx]
        dir_bonus = -15.0 if (p_next[0] < -3.0 or p_next[1] < -3.0) else 15.0
        score = min_d + dir_bonus
        if score < best_score:
            best, best_score = track, score
    return best


def signature(path, index):
    return path[np.clip(index + MATCH_OFFSETS, 0, len(path) - 1)]


def local_tangent(path, index, step=14):
    """計算路徑在 index 附近的前進單位切線向量。"""
    n = len(path)
    i1 = min(n - 1, index + step)
    i0 = max(0, i1 - step)
    delta = path[i1] - path[i0]
    norm = float(np.linalg.norm(delta))
    if norm < 1e-4:
        return None
    return delta / norm


def match_path(tracks, previous, center, max_offset=MAX_OFFSET):
    """第一層：比對上一幀錨點前後的線形。"""
    best, best_cost = None, float("inf")
    old_anchor = previous[len(previous) // 2]
    for track in tracks:
        path = track.points
        indices = np.flatnonzero(np.linalg.norm(path - old_anchor, axis=1) <= MAX_SHIFT)
        if not len(indices):
            continue
        samples = signature(path, indices[:, None])
        shift = path[indices] - old_anchor
        error = np.linalg.norm(samples - previous - shift[:, None, :], axis=2).mean(axis=1)
        cost = error + 0.30 * np.linalg.norm(shift, axis=1)
        j = int(cost.argmin())
        if error[j] > MATCH_ERR_MAX or cost[j] >= best_cost:
            continue
        i = indices[j]
        lo, hi = max(0, i - MAX_SHIFT), i + 2 * LOOKAHEAD + 1
        distances = np.linalg.norm(path[lo:hi] - center, axis=1)
        idx = lo + int(distances.argmin())
        if distances.min() <= max_offset or (idx == 0 and distances.min() <= max_offset + 35):
            best, best_cost = (track, idx), cost[j]
    return best


def fallback_match_by_heading(tracks, last_anchor, last_tangent, center,
                              max_offset=MAX_OFFSET, allow_sharp_turn=False):
    """
    第二層方向連續性重鎖：
    - 一般情況：尋找距離中心/上次錨點夠近、且前進切線夾角 < 75° 的線段。
    - allow_sharp_turn=True（連續失線 >= 6 幀）：允許 140~155° 尖角重鎖（仍拒絕 180° 原路倒退），
      避免在銳角轉彎處永久卡死。
    """
    if not tracks or last_tangent is None:
        return None
    min_dot = -0.92 if allow_sharp_turn else math.cos(math.radians(FALLBACK_ANGLE_DEG))
    best, best_score = None, float("inf")
    for track in tracks:
        path = track.points
        if len(path) < 8:
            continue
        d_center = np.linalg.norm(path - center, axis=1)
        idx = int(d_center.argmin())
        dist_c = float(d_center[idx])
        if dist_c > max_offset + 20.0:
            continue
        if len(path) - 1 - idx < 6:
            continue
        tan = local_tangent(path, idx, step=14)
        if tan is None:
            continue
        dot = float(np.dot(tan, last_tangent))
        if dot < min_dot:
            continue
        dist_prev = float(np.linalg.norm(path[idx] - last_anchor)) if last_anchor is not None else dist_c
        if allow_sharp_turn and dist_prev > 55.0:
            continue
        score = dist_c * 0.65 + dist_prev * 0.35 + (1.0 - max(0.0, dot)) * 35.0
        if score < best_score:
            best, best_score = (track, idx), score
    return best


def at_finish(path, index, marker):
    """檢查 ID 4 是否在前方線尾左側。"""
    if marker is None or len(path) - 1 - index > 2 * LOOKAHEAD:
        return False
    dx, dy = path[-1] - marker.center
    if not 0.35 * marker.size <= dx <= 2.2 * marker.size or abs(dy) > 0.85 * marker.size:
        return False
    tail = path[max(0, index - 12):]
    if len(tail) < 3:
        return True
    return (tail[0, 0] - tail[-1, 0] > 0.80 * (len(tail) - 1)
            and np.ptp(tail[:, 1]) < max(12, 0.30 * len(tail)))


def apply_tello_deadzone(vx_img, vy_img, min_speed=MIN_MOVE_RC):
    """將影像速度 (vx_img: 右+, vy_img: 下+) 轉為 Tello RC (lr, 0, ud, 0)。"""
    mag = math.hypot(vx_img, vy_img)
    if mag < 1e-3:
        return HOVER
    if mag < min_speed:
        scale = min_speed / mag
        vx_img *= scale
        vy_img *= scale
    if math.hypot(vx_img, vy_img) > MAX_TOTAL_RC:
        scale = MAX_TOTAL_RC / math.hypot(vx_img, vy_img)
        vx_img *= scale
        vy_img *= scale

    lr = int(round(vx_img))
    ud = int(round(-vy_img))
    if ud > 0:
        ud = min(MAX_TOTAL_RC, ud + UP_BOOST_RC)
    lr = int(max(-MAX_TOTAL_RC, min(MAX_TOTAL_RC, lr)))
    ud = int(max(-MAX_TOTAL_RC, min(MAX_TOTAL_RC, ud)))
    return (lr, 0, ud, 0)


def steer(delta, limit, min_speed=9.0):
    """溫和朝指定向量移動，避免拉回速度過猛造成超調震盪。"""
    length = float(np.linalg.norm(delta))
    if length < 3.0:
        return HOVER
    speed = min(float(limit), max(float(min_speed), length * 0.25))
    vel = (delta / length) * speed
    return apply_tello_deadzone(float(vel[0]), float(vel[1]), min_speed=min_speed)


def follow(path, index, center, pid, near_fork, cruise_rc, slow_rc, center_only_off, dist_scale=1.0):
    """沿前視方向推進 + 強阻尼法向 PD 置中；高偏移時平順降速邊走邊修，徹底消除左右震盪。"""
    anchor = path[index]
    remaining = len(path) - 1 - index
    if remaining < 6:
        pid.reset()
        return Plan("LINE END - HOVER", path=path, anchor=anchor)

    offset = float(np.linalg.norm(anchor - center))
    eff_slow = min(float(cruise_rc), float(slow_rc))

    # 僅在嚴重偏離 (> center_only_off，預設 65px) 才暫停前進溫和拉回，避免 Bang-Bang 震盪
    if offset > center_only_off:
        return Plan("CENTER", steer(anchor - center, 11.0, min_speed=9.0),
                    path, anchor, anchor)

    ahead = min(3 * LOOKAHEAD, remaining)
    bend = np.linalg.norm(path[index + ahead] - anchor) < 0.92 * ahead
    reach = LOOKAHEAD // 2 if bend or near_fork else LOOKAHEAD
    target = path[index + min(reach, remaining)]
    chord = float(np.linalg.norm(target - anchor))
    if chord < 2.0:
        pid.reset()
        return Plan("UNCLEAR TURN - HOVER", path=path, anchor=anchor)

    tangent = (target - anchor) / chord
    normal = np.array([-tangent[1], tangent[0]])
    raw_error = float(np.dot(anchor - center, normal))
    # 依目前線寬比例縮放誤差，確保即使離牆較近也不會讓等效增益暴衝
    scaled_error = raw_error * dist_scale
    correction = pid.update(scaled_error, normal, time.monotonic())

    slow = bend or near_fork or (offset > SLOW_OFFSET_THRESH) or (remaining < 2 * LOOKAHEAD)
    speed = eff_slow if slow else float(cruise_rc)

    # 偏離較大 (> 35px) 時進一步平順縮減沿線速度，讓法向阻尼溫和把飛機帶回線上
    if offset > SLOW_OFFSET_THRESH:
        ratio = max(0.55, 1.0 - (offset - SLOW_OFFSET_THRESH) / max(20.0, float(center_only_off - SLOW_OFFSET_THRESH)) * 0.45)
        speed = max(float(MIN_MOVE_RC), speed * ratio)

    along_spd = max(float(MIN_MOVE_RC) if chord >= 4.0 else 7.0, min(speed, 0.95 * chord))
    velocity = along_spd * tangent + correction * normal
    rc = apply_tello_deadzone(float(velocity[0]), float(velocity[1]), min_speed=MIN_MOVE_RC)
    return Plan("TRACE SLOW" if slow else "TRACE", rc, path, anchor, target,
                cross_error=raw_error, correction=correction)


class AstraLineFollower:
    """專責 State 2 骨架追線、方向/尖角重鎖與岔路確認。"""
    def __init__(self):
        self.pid = CrossTrackPID()
        self.reset()

    def reset(self):
        self.previous = None
        self.last_anchor = None
        self.last_tangent = None
        self.pending_fork = None
        self.locked_fork = None
        self.fork_hits = 0
        self.lost_frames = 0
        self.last_anchor_err = np.array([0.0, 0.0])
        self.pid.reset()

    def interrupt(self):
        self.fork_hits = 0
        self.pid.reset()

    def check_fork(self, track, index):
        path = track.points
        if self.locked_fork is not None:
            matches = [(i, name) for i, name in track.forks if name == self.locked_fork]
            if not matches:
                self.locked_fork = None
                return True, "", None
            i, name = min(matches, key=lambda pair: abs(pair[0] - index))
            if i - index > FORK_DISTANCE + MAX_SHIFT:
                self.locked_fork = None
                return True, "", None
            if index - i <= LOOKAHEAD:
                return True, name, path[i]
            self.locked_fork = None

        if track.blocked_end and len(path) - 1 - index <= FORK_DISTANCE:
            self.fork_hits = 0
            return False, "UNKNOWN FORK - HOVER", path[-1]
        if track.blocked_start and index <= LOOKAHEAD:
            self.fork_hits = 0
            return False, "UNKNOWN FORK - HOVER", path[0]

        for i, name in track.forks:
            limit = FORK_DISTANCE + (MAX_SHIFT if self.pending_fork == name else 0)
            if -LOOKAHEAD <= i - index <= limit:
                if name != self.pending_fork:
                    self.pending_fork, self.fork_hits = name, 0
                self.fork_hits += 1
                if self.fork_hits < FORK_FRAMES:
                    return False, f"CHECK {name} {self.fork_hits}/{FORK_FRAMES}", path[i]
                self.locked_fork = name
                self.pending_fork, self.fork_hits = None, 0
                return True, name, path[i]
        if self.pending_fork is not None:
            self.pending_fork = None
            self.fork_hits = 0
        return True, "", None

    def update(self, tracks, mask_shape, markers_2d, cruise_rc, slow_rc, center_only_off, dist_scale=1.0):
        center = np.array([mask_shape[1] / 2.0, mask_shape[0] / 2.0])
        finish_2d = markers_2d.get(END_ARUCO_ID)
        relocked = False

        if self.previous is None:
            start_2d = markers_2d.get(START_ARUCO_ID)
            track = entry_path(tracks, start_2d, center)
            if track is None:
                self.lost_frames += 1
                return Plan("SEARCHING ENTRY LINE - HOVER"), False
            dists = np.linalg.norm(track.points - center, axis=1)
            index = 0 if start_2d is not None else int(dists.argmin())
        else:
            match = match_path(tracks, self.previous, center, max_offset=MAX_OFFSET)
            if match is None:
                match = fallback_match_by_heading(
                    tracks, self.last_anchor, self.last_tangent, center,
                    max_offset=MAX_OFFSET, allow_sharp_turn=False,
                )
                if match is None and self.lost_frames >= SHARP_CORNER_LOST_FRAMES:
                    match = fallback_match_by_heading(
                        tracks, self.last_anchor, self.last_tangent, center,
                        max_offset=MAX_OFFSET, allow_sharp_turn=True,
                    )
                if match is not None:
                    relocked = True
                    self.pid.reset()
            if match is None:
                self.interrupt()
                self.lost_frames += 1
                if self.lost_frames <= LOST_LINE_RECOVER_FRAMES:
                    if np.linalg.norm(self.last_anchor_err) > 8.0:
                        rec_rc = steer(self.last_anchor_err, 11.0, min_speed=9.0)
                    elif self.last_tangent is not None and self.lost_frames <= 18:
                        rec_rc = apply_tello_deadzone(
                            float(self.last_tangent[0] * 10.0),
                            float(self.last_tangent[1] * 10.0),
                            min_speed=10.0,
                        )
                    else:
                        rec_rc = HOVER
                    return Plan(f"LOST RECOVER ({self.lost_frames}/{LOST_LINE_RECOVER_FRAMES})", rec_rc), False
                return Plan("LOST LINE - HOVER"), False
            track, index = match

        self.lost_frames = 0
        path = track.points
        self.last_anchor = path[index].copy()
        self.last_anchor_err = path[index] - center
        tan = local_tangent(path, index, step=14)
        if tan is not None:
            if self.last_tangent is None or relocked:
                self.last_tangent = tan
            else:
                blended = 0.65 * self.last_tangent + 0.35 * tan
                bn = float(np.linalg.norm(blended))
                self.last_tangent = (blended / bn) if bn > 1e-4 else tan

        allowed, label, joint = self.check_fork(track, index)
        if not allowed:
            self.pid.reset()
            return Plan(label, path=path, anchor=path[index], junction=joint), False

        self.previous = signature(path, index)
        reached_end_geom = (
            not track.blocked_end
            and not any(i >= index for i, _ in track.forks)
            and at_finish(path, index, finish_2d)
        )
        plan = follow(
            path, index, center, self.pid, joint is not None,
            cruise_rc, slow_rc, center_only_off, dist_scale=dist_scale,
        )
        if relocked:
            plan.status = f"RELOCK | {plan.status}"
        if joint is not None:
            plan.status = f"{label} | {plan.status}"
            plan.junction = joint
        return plan, reached_end_geom


# ==========================================
# 安全起降、狀態重置與鍵盤控制
# ==========================================
def reset_all_pids(aruco_pids, follower):
    for p in aruco_pids:
        p.reset()
    follower.interrupt()


def reset_mission_state(follower, aruco_pids=None):
    global current_state, target_reached_counter, end_detect_counter
    global s3_lost_frames, last_s3_x_err, last_s3_y_err
    global ref_line_width, smooth_line_width
    current_state = 0
    target_reached_counter = 0
    end_detect_counter = 0
    s3_lost_frames = 0
    last_s3_x_err = 0.0
    last_s3_y_err = 0.0
    ref_line_width = LINE_WIDTH_DEFAULT_PX
    smooth_line_width = LINE_WIDTH_DEFAULT_PX
    follower.reset()
    if aruco_pids is not None:
        for p in aruco_pids:
            p.reset()


def async_takeoff(drone, follower, aruco_pids):
    global is_flying, is_busy_cmd, manual_hold
    if is_busy_cmd or is_flying:
        print(f"[WARN] 忽略起飛指令 (is_busy_cmd={is_busy_cmd}, is_flying={is_flying})")
        return
    is_busy_cmd = True
    try:
        manual_hold = False
        reset_mission_state(follower, aruco_pids)
        print("[CMD] 發送 takeoff 指令中...")
        drone.takeoff()
        reset_mission_state(follower, aruco_pids)
        is_flying = True
        print(f"[INFO] Takeoff complete | Height={safe_get(drone.get_height)}cm | Yaw={safe_get(drone.get_yaw)}°")
    except Exception as e:
        print(f"[Takeoff Error] {e}")
    finally:
        is_busy_cmd = False


def async_land(drone):
    global is_flying, is_busy_cmd, manual_hold
    if is_busy_cmd:
        print("[WARN] 忽略重複降落指令 (is_busy_cmd=True)")
        return
    is_busy_cmd = True
    manual_hold = True
    try:
        drone.send_rc_control(0, 0, 0, 0)
        time.sleep(0.2)
        print("[CMD] 發送 land 指令中...")
        drone.land()
        is_flying = False
        print("[INFO] Land complete")
    except Exception as e:
        print(f"[Land Error] {e}")
    finally:
        is_busy_cmd = False


def sync_emergency_land(drone):
    global is_flying, manual_hold
    manual_hold = True
    try:
        drone.send_rc_control(0, 0, 0, 0)
        time.sleep(0.15)
        if is_flying:
            print("[EMERGENCY] ESC 觸發同步急降...")
            drone.land()
            is_flying = False
    except Exception as e:
        print(f"[Emergency Land Error] {e}")


def keyboard(drone, key, follower, aruco_pids):
    global dry_run, manual_hold, manual_cmd_until, current_state, recording_on
    global track_start_time, wall_yaw, target_reached_counter, end_detect_counter

    fb_speed = 40
    lf_speed = 40
    ud_speed = 45
    degree = 45

    if key == ord("1"):
        threading.Thread(target=async_takeoff, args=(drone, follower, aruco_pids), daemon=True).start()
    elif key == ord("2"):
        threading.Thread(target=async_land, args=(drone,), daemon=True).start()
    elif key == ord("3"):
        manual_hold = True
        manual_cmd_until = 0.0
        drone.send_rc_control(0, 0, 0, 0)
        follower.interrupt()
        print("[MANUAL] Emergency Hover Stop! 已鎖定懸停 (RC=0,0,0,0)，按 [g] 恢復自動控制或 [2] 降落")
    elif key == ord("g"):
        if manual_hold:
            manual_hold = False
            reset_all_pids(aruco_pids, follower)
            print("[INFO] 已解除懸停鎖定，恢復自動控制")
    elif key == ord("t"):
        dry_run = not dry_run
        manual_hold = False
        reset_mission_state(follower, aruco_pids)
        print(f"\n[TEST] 地面模擬模式 (Dry-Run): {'開啟' if dry_run else '關閉'}\n")
    elif key == ord("k"):
        recording_on = not recording_on
        print(f"[REC] 除錯錄影: {'開啟' if recording_on else '暫停'}")
    elif key == ord("r"):
        manual_hold = False
        reset_mission_state(follower, aruco_pids)
        print(f"[INFO] State reset to 0 (Start ID={START_ARUCO_ID} -> End ID={END_ARUCO_ID})")
    elif key == ord("n"):
        current_state = min(4, current_state + 1)
        target_reached_counter = 0
        end_detect_counter = 0
        reset_all_pids(aruco_pids, follower)
        if current_state == 2:
            manual_hold = False
            follower.reset()
            track_start_time = time.time()
            wall_yaw = float(safe_get(drone.get_yaw, 0))
        print(f"[MANUAL] Forced jump to STATE {current_state} (wall_yaw={wall_yaw:.1f}°)")
    elif key == ord("b"):
        current_state = max(0, current_state - 1)
        target_reached_counter = 0
        end_detect_counter = 0
        reset_all_pids(aruco_pids, follower)
        print(f"[MANUAL] Forced back to STATE {current_state}")
    elif key == ord("w"):
        manual_cmd_until = time.time() + MANUAL_CMD_HOLD_S
        drone.send_rc_control(0, fb_speed, 0, 0)
    elif key == ord("s"):
        manual_cmd_until = time.time() + MANUAL_CMD_HOLD_S
        drone.send_rc_control(0, -fb_speed, 0, 0)
    elif key == ord("a"):
        manual_cmd_until = time.time() + MANUAL_CMD_HOLD_S
        drone.send_rc_control(-lf_speed, 0, 0, 0)
    elif key == ord("d"):
        manual_cmd_until = time.time() + MANUAL_CMD_HOLD_S
        drone.send_rc_control(lf_speed, 0, 0, 0)
    elif key == ord("x"):
        manual_cmd_until = time.time() + MANUAL_CMD_HOLD_S
        drone.send_rc_control(0, 0, ud_speed, 0)
    elif key == ord("z"):
        manual_cmd_until = time.time() + MANUAL_CMD_HOLD_S
        drone.send_rc_control(0, 0, -ud_speed, 0)
    elif key == ord("c"):
        manual_cmd_until = time.time() + MANUAL_CMD_HOLD_S
        drone.send_rc_control(0, 0, 0, degree)
    elif key == ord("v"):
        manual_cmd_until = time.time() + MANUAL_CMD_HOLD_S
        drone.send_rc_control(0, 0, 0, -degree)
    elif key == ord("5"):
        print(
            f"[QUERY] Height:{safe_get(drone.get_height)}cm | "
            f"ToF:{safe_get(drone.get_distance_tof)}cm | Yaw:{safe_get(drone.get_yaw)}°"
        )
    elif key == ord("6"):
        print(f"[QUERY] Battery:{safe_get(drone.get_battery)}% | Temp:{safe_get(drone.get_temperature)}°C")


# ==========================================
# 視覺化疊加
# ==========================================
def draw_overlay(display_frame, tracks, plan, work_scale, rc, center_only_off):
    h, w = display_frame.shape[:2]
    inv_scale = 1.0 / work_scale
    center = (w // 2, h // 2)

    def to_full(p):
        return (int(round(p[0] * inv_scale)), int(round(p[1] * inv_scale)))

    cv2.circle(display_frame, center, int(round(center_only_off * inv_scale)), (90, 90, 90), 1)

    for tr in tracks:
        pts = np.rint(tr.points * inv_scale).astype(np.int32)
        cv2.polylines(display_frame, [pts], False, (200, 120, 40), 1)
        for fi, _ in tr.forks:
            if 0 <= fi < len(tr.points):
                cv2.circle(display_frame, to_full(tr.points[fi]), 8, (0, 165, 255), 1)

    if plan is not None:
        if plan.path is not None:
            pts = np.rint(plan.path * inv_scale).astype(np.int32)
            cv2.polylines(display_frame, [pts], False, (25, 235, 55), 3)
        if plan.junction is not None:
            cv2.circle(display_frame, to_full(plan.junction), 16, (0, 220, 255), 3)
        if plan.anchor is not None:
            cv2.circle(display_frame, to_full(plan.anchor), 6, (255, 255, 255), -1)
        if plan.target is not None:
            cv2.circle(display_frame, to_full(plan.target), 8, (255, 0, 255), 2)

    cv2.drawMarker(display_frame, center, (0, 255, 0), cv2.MARKER_CROSS, 22, 2)
    lr, _, ud, _ = rc
    if lr or ud:
        tip = (center[0] + 5 * lr, center[1] - 5 * ud)
        cv2.arrowedLine(display_frame, center, tip, (255, 215, 0), 3, tipLength=0.25)


# ==========================================
# 主迴圈
# ==========================================
def main():
    global current_state, track_start_time, target_reached_counter, end_detect_counter
    global wall_yaw, last_s3_x_err, last_s3_y_err, s3_lost_frames
    global ref_line_width, smooth_line_width

    recorder = DebugRecorder(tag="lab11_v3", panel_w=640, panel_h=480, fps=25.0)

    intrinsic, distortion = load_calibration()
    if intrinsic is None or distortion is None:
        print("[ERROR] 無法讀取 calibration_result.xml！")
        recorder.close()
        return

    # 加快起點/終點 ArUco 3D 對齊：克服 Tello RC<9 死區並加上 D 阻尼防超調
    x_pid = SimplePID(kp=0.58, ki=0.0, kd=0.12, min_output=9, max_output=25, deadband=4.5)
    y_pid = SimplePID(kp=0.68, ki=0.0, kd=0.12, min_output=9, max_output=25, deadband=4.5)
    z_pid = SimplePID(kp=0.80, ki=0.0, kd=0.12, min_output=8, max_output=25, deadband=5.0)
    yaw_pid = SimplePID(kp=1.8, ki=0.0, kd=0.10, min_output=8, max_output=25, deadband=4.0)
    aruco_pids = [x_pid, y_pid, z_pid, yaw_pid]

    follower = AstraLineFollower()

    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    parameters = make_aruco_params()

    cv2.namedWindow("Tuning")
    cv2.createTrackbar("BlackThresh", "Tuning", BLACK_THRESH, 150, lambda _: None)
    cv2.createTrackbar("MorphKernel", "Tuning", MORPH_KERNEL, 21, lambda _: None)
    cv2.createTrackbar("CruiseSpd", "Tuning", CRUISE_RC, 26, lambda _: None)
    cv2.createTrackbar("SlowSpd", "Tuning", SLOW_RC, 20, lambda _: None)
    cv2.createTrackbar("OffsetTol", "Tuning", CENTER_ONLY_OFFSET, 100, lambda _: None)
    cv2.createTrackbar("ArUcoPad%", "Tuning", ARUCO_PAD_PCT, 80, lambda _: None)
    cv2.createTrackbar("AdaptBin", "Tuning", 0, 1, lambda _: None)
    cv2.createTrackbar("Kp x100", "Tuning", round(100 * LINE_KP), 120, lambda _: None)
    cv2.createTrackbar("Ki x100", "Tuning", round(100 * LINE_KI), 50, lambda _: None)
    cv2.createTrackbar("Kd x1000", "Tuning", round(1000 * LINE_KD), 350, lambda _: None)

    drone = Tello()
    drone.connect()
    print("=" * 78)
    print(f"[SYSTEM] Tello Connected | Battery: {safe_get(drone.get_battery)}% | Temp: {safe_get(drone.get_temperature)}°C")
    print(f"[LAB 11 v3 REC] 強阻尼防震盪+剪枝防偽岔口+線寬距離保護版 | 起點 ID:{START_ARUCO_ID} -> 終點 ID:{END_ARUCO_ID}")
    print("快捷鍵: [1]起飛 [2]降落 [3]急停鎖定 [g]恢復自動 [t]地面模擬 [k]錄影開關 [r]重置 [n/b]切狀態 [ESC]急降")
    print("=" * 78)
    drone.streamon()
    time.sleep(2)
    frame_read = drone.get_frame_read()

    prev_frame = None
    last_process_time = 0.0
    last_rc_time = 0.0
    last_debug_print = 0.0
    min_frame_dt = 1.0 / MAX_PROCESS_HZ

    try:
        while True:
            now = time.time()
            frame = frame_read.frame

            if frame is None or frame is prev_frame or (now - last_process_time) < min_frame_dt:
                key = cv2.waitKey(5) & 0xFF
                if key != 255 and key != -1:
                    if key == 27:
                        sync_emergency_land(drone)
                        break
                    keyboard(drone, key, follower, aruco_pids)
                elif (
                    is_flying and not dry_run and not is_busy_cmd
                    and manual_hold and now > manual_cmd_until and (now - last_rc_time) >= 0.1
                ):
                    drone.send_rc_control(0, 0, 0, 0)
                    last_rc_time = now
                continue

            prev_frame = frame
            last_process_time = now

            display_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)

            corners, ids, _ = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)
            if ids is not None:
                aruco.drawDetectedMarkers(display_frame, corners, ids)

            thresh_val = cv2.getTrackbarPos("BlackThresh", "Tuning")
            morph_size = cv2.getTrackbarPos("MorphKernel", "Tuning")
            cruise_spd_cfg = max(10, cv2.getTrackbarPos("CruiseSpd", "Tuning"))
            slow_spd_cfg = max(9, cv2.getTrackbarPos("SlowSpd", "Tuning"))
            offset_tol_cfg = max(25, cv2.getTrackbarPos("OffsetTol", "Tuning"))
            aruco_pad_pct = cv2.getTrackbarPos("ArUcoPad%", "Tuning")
            adapt_mode = cv2.getTrackbarPos("AdaptBin", "Tuning")
            gains = (
                cv2.getTrackbarPos("Kp x100", "Tuning") / 100.0,
                cv2.getTrackbarPos("Ki x100", "Tuning") / 100.0,
                cv2.getTrackbarPos("Kd x1000", "Tuning") / 1000.0,
            )
            if gains != follower.pid.gains:
                follower.pid.gains = gains
                follower.pid.reset()

            full_mask = preprocess_wall_line(
                gray, corners, thresh_val, morph_size,
                adapt_mode=adapt_mode, aruco_pad_pct=aruco_pad_pct,
            )
            work_mask, work_scale = make_work_mask(full_mask)
            markers_2d = extract_markers_2d(corners, ids, work_scale)
            tracks = centerlines(work_mask)

            curr_yaw = safe_get(drone.get_yaw, 0)
            height_cm = safe_get(drone.get_height, 0)
            tof_cm = safe_get(drone.get_distance_tof, 999)

            lr_speed, fwd_speed, up_speed, yaw_cmd = 0, 0, 0, 0
            status_text = "Waiting..."
            debug_detail = ""
            plan = None
            dist_scale = 1.0

            # ==========================================================
            # State 0 & 1: 尋找並 3D 對齊起點 ArUco ID = 2
            # ==========================================================
            if current_state in (0, 1):
                found, rvec, tvec, x_err, y_err, dist, yaw_deg = get_marker_pose(
                    corners, ids, START_ARUCO_ID, MARKER_LENGTH, intrinsic, distortion
                )
                if found:
                    if current_state == 0:
                        target_reached_counter = 0
                        reset_all_pids(aruco_pids, follower)
                        print(
                            f"\n[STATE 0 -> 1] 偵測到起點 ArUco ID {START_ARUCO_ID} | "
                            f"距離:{dist:.1f}cm | X:{x_err:+.1f} | Y:{y_err:+.1f}"
                        )
                    current_state = 1
                    draw_aruco_axis(display_frame, intrinsic, distortion, rvec, tvec, 10)
                    z_err = dist - WALL_TARGET_DIST
                    yaw_diff = (yaw_deg % 360.0) - 180.0

                    lr_speed = x_pid.update(x_err)
                    up_speed = y_pid.update(y_err)
                    fwd_speed = z_pid.update(z_err)
                    yaw_cmd = yaw_pid.update(yaw_diff)

                    ok_z = abs(z_err) <= 12.0
                    ok_x = abs(x_err) <= 10.0
                    ok_y = abs(y_err) <= 10.0
                    ok_yaw = abs(yaw_diff) <= 8.0
                    is_aligned = ok_z and ok_x and ok_y and ok_yaw

                    if is_flying or dry_run:
                        if is_aligned:
                            target_reached_counter = min(ALIGN_CONFIRM_FRAMES, target_reached_counter + 1)
                        else:
                            target_reached_counter = max(0, target_reached_counter - 1)
                    else:
                        target_reached_counter = 0

                    status_text = (
                        f"S1[Align Start ID:{START_ARUCO_ID}] Z:{dist:.0f} X:{x_err:+.0f} Y:{y_err:+.0f} "
                        f"Yaw:{yaw_diff:+.0f} ({target_reached_counter}/{ALIGN_CONFIRM_FRAMES}) | Lines:{len(tracks)}"
                    )
                    debug_detail = (
                        f"Start ID{START_ARUCO_ID} | Dist:{dist:.1f}({'OK' if ok_z else 'NG'}) "
                        f"X:{x_err:+.1f}({'OK' if ok_x else 'NG'}) Y:{y_err:+.1f}({'OK' if ok_y else 'NG'}) "
                        f"YawDiff:{yaw_diff:+.1f}({'OK' if ok_yaw else 'NG'}) Tracks:{len(tracks)}"
                    )

                    if (is_flying or dry_run) and target_reached_counter >= ALIGN_CONFIRM_FRAMES:
                        target_reached_counter = 0
                        end_detect_counter = 0
                        reset_all_pids(aruco_pids, follower)
                        follower.reset()
                        wall_yaw = ((curr_yaw + yaw_diff + 180.0) % 360.0) - 180.0
                        track_start_time = now
                        est_w = estimate_line_width(work_mask)
                        if est_w is not None and 5.0 <= est_w <= 22.0:
                            ref_line_width = est_w
                            smooth_line_width = est_w
                        else:
                            ref_line_width = LINE_WIDTH_DEFAULT_PX
                            smooth_line_width = LINE_WIDTH_DEFAULT_PX
                        current_state = 2
                        print(
                            f"\n[STATE 1 -> 2] 起點 ID {START_ARUCO_ID} 對齊完成！鎖定 wall_yaw={wall_yaw:.1f}° "
                            f"| ref_line_w={ref_line_width:.1f}px，啟動 Lab11 v3 追線 -> 目標 ID {END_ARUCO_ID}\n"
                        )
                else:
                    target_reached_counter = max(0, target_reached_counter - 1)
                    detected_list = ids.flatten().tolist() if ids is not None else []
                    status_text = f"S{current_state}: Searching Start ID {START_ARUCO_ID}... | Lines:{len(tracks)}"
                    debug_detail = f"Searching Start ID {START_ARUCO_ID} (畫面 IDs:{detected_list}, Tracks:{len(tracks)})"

            # ==========================================================
            # State 2: 強阻尼骨架追線 + 剪枝防偽岔口 + 線寬距離保護
            # ==========================================================
            elif current_state == 2:
                elapsed = now - track_start_time

                # 先以目前平滑線寬計算距離增益縮放比例
                if smooth_line_width > 2.0:
                    dist_scale = float(np.clip(ref_line_width / smooth_line_width, 0.55, 1.45))

                plan, reached_end_geom = follower.update(
                    tracks, work_mask.shape, markers_2d,
                    cruise_spd_cfg, slow_spd_cfg, offset_tol_cfg,
                    dist_scale=dist_scale,
                )

                # 更新目前黑線寬度（只在有錨點且非岔口處更新，避免交會處加粗干擾）
                if plan.anchor is not None and plan.junction is None:
                    cur_w = estimate_line_width(work_mask, anchor=plan.anchor)
                    if cur_w is not None and 4.0 <= cur_w <= 35.0:
                        smooth_line_width = 0.88 * smooth_line_width + 0.12 * cur_w

                found_end, _, _, end_x_err, end_y_err, end_dist, _ = get_marker_pose(
                    corners, ids, END_ARUCO_ID, MARKER_LENGTH, intrinsic, distortion
                )
                entering_s3 = False
                if elapsed >= MIN_TRACK_TIME_S and found_end:
                    end_in_zone = (abs(end_x_err) <= END_CAPTURE_XY_CM) and (abs(end_y_err) <= END_CAPTURE_XY_CM)
                    end_at_tail = reached_end_geom or ("LINE END" in plan.status)
                    if end_in_zone or end_at_tail:
                        end_detect_counter += 1
                    else:
                        end_detect_counter = max(0, end_detect_counter - 1)

                    if end_detect_counter >= END_CONFIRM_FRAMES or (end_at_tail and end_detect_counter >= 2):
                        print(
                            f"\n[STATE 2 -> 3] 抵達終點 ArUco ID {END_ARUCO_ID} "
                            f"(Dist:{end_dist:.1f}cm, X:{end_x_err:+.1f}, Y:{end_y_err:+.1f}, "
                            f"追線耗時:{elapsed:.1f}s) -> 進入降落對齊\n"
                        )
                        reset_all_pids(aruco_pids, follower)
                        target_reached_counter = 0
                        end_detect_counter = 0
                        last_s3_x_err = end_x_err
                        last_s3_y_err = end_y_err
                        s3_lost_frames = 0
                        current_state = 3
                        entering_s3 = True
                        status_text = f"S2->S3 Brake for End ID {END_ARUCO_ID}"
                        debug_detail = "Transitioning to State 3 (braking 1 frame)"
                else:
                    end_detect_counter = max(0, end_detect_counter - 1)

                if not entering_s3:
                    yaw_hold_err = ((wall_yaw - curr_yaw + 180.0) % 360.0) - 180.0
                    yaw_cmd = int(max(-20, min(20, round(yaw_hold_err * YAW_HOLD_KP))))

                    lr_speed, fwd_speed, up_speed, _ = plan.rc

                    # 線寬距離保護：漂太近牆壁時溫和後退，太遠時溫和前進
                    w_ratio = smooth_line_width / max(4.0, ref_line_width)
                    if plan.anchor is not None and plan.junction is None:
                        if w_ratio > LINE_WIDTH_VERY_NEAR:
                            fwd_speed = -8
                        elif w_ratio > LINE_WIDTH_NEAR_RATIO:
                            fwd_speed = -6
                        elif w_ratio < LINE_WIDTH_FAR_RATIO:
                            fwd_speed = 6

                    if up_speed < 0 and 0 < tof_cm < MIN_SAFE_TOF_CM:
                        up_speed = 0
                    if up_speed > 0 and height_cm > MAX_SAFE_HEIGHT_CM:
                        up_speed = 0

                    status_text = (
                        f"S2[{plan.status}] Cross:{plan.cross_error:+.1f}px Corr:{plan.correction:+.1f} "
                        f"W:{smooth_line_width:.1f}/{ref_line_width:.1f} | Lines:{len(tracks)}"
                    )
                    debug_detail = (
                        f"T:{elapsed:.1f}s {plan.status} | Tracks:{len(tracks)} "
                        f"Cross:{plan.cross_error:+.1f} Corr:{plan.correction:+.1f} "
                        f"W:{smooth_line_width:.1f}/{ref_line_width:.1f}(x{dist_scale:.2f}) "
                        f"YawErr:{yaw_hold_err:+.1f}° H:{height_cm} ToF:{tof_cm}"
                    )

            # ==========================================================
            # State 3: 看到終點 ArUco ID = 4，3D 精準對齊後降落
            # ==========================================================
            elif current_state == 3:
                found, rvec, tvec, x_err, y_err, dist, yaw_deg = get_marker_pose(
                    corners, ids, END_ARUCO_ID, MARKER_LENGTH, intrinsic, distortion
                )
                if found:
                    s3_lost_frames = 0
                    last_s3_x_err = x_err
                    last_s3_y_err = y_err
                    draw_aruco_axis(display_frame, intrinsic, distortion, rvec, tvec, 10)
                    z_err = dist - WALL_TARGET_DIST
                    yaw_diff = (yaw_deg % 360.0) - 180.0

                    lr_speed = x_pid.update(x_err)
                    up_speed = y_pid.update(y_err)
                    fwd_speed = z_pid.update(z_err)
                    yaw_cmd = yaw_pid.update(yaw_diff)

                    is_centered = (
                        (abs(x_err) <= 10.0)
                        and (abs(y_err) <= 10.0)
                        and (abs(z_err) <= 15.0)
                        and (dist >= MIN_LAND_DIST)
                    )
                    if is_centered:
                        target_reached_counter = min(LAND_CONFIRM_FRAMES, target_reached_counter + 1)
                    else:
                        target_reached_counter = max(0, target_reached_counter - 1)

                    status_text = (
                        f"S3[Align Land ID:{END_ARUCO_ID}] Z:{dist:.0f} X:{x_err:+.0f} Y:{y_err:+.0f} "
                        f"({target_reached_counter}/{LAND_CONFIRM_FRAMES})"
                    )
                    debug_detail = (
                        f"End ID{END_ARUCO_ID} | Dist:{dist:.1f} X:{x_err:+.1f} Y:{y_err:+.1f} "
                        f"LandCnt:{target_reached_counter}/{LAND_CONFIRM_FRAMES}"
                    )

                    if (is_flying or dry_run) and target_reached_counter >= LAND_CONFIRM_FRAMES:
                        current_state = 4
                        if dry_run:
                            print(f"\n[DRY-RUN] 到達終點 ID {END_ARUCO_ID}，模擬降落完成！\n")
                        else:
                            print(f"\n[STATE 3 -> 4] 到達終點 ID {END_ARUCO_ID}，執行降落！\n")
                            threading.Thread(target=async_land, args=(drone,), daemon=True).start()
                else:
                    s3_lost_frames += 1
                    target_reached_counter = max(0, target_reached_counter - 1)
                    if s3_lost_frames <= 45:
                        if abs(last_s3_x_err) > 5.0:
                            lr_speed = 11 if last_s3_x_err > 0 else -11
                        if abs(last_s3_y_err) > 5.0:
                            up_speed = 11 if last_s3_y_err > 0 else -11
                        if s3_lost_frames >= 15:
                            fwd_speed = -6
                        status_text = f"S3: Re-acquiring End ID {END_ARUCO_ID} ({s3_lost_frames}/45)..."
                        debug_detail = (
                            f"S3 Lost ID {END_ARUCO_ID} ({s3_lost_frames}/45), "
                            f"last(X:{last_s3_x_err:+.1f}, Y:{last_s3_y_err:+.1f})"
                        )
                    else:
                        lr_speed, fwd_speed, up_speed, yaw_cmd = 0, 0, 0, 0
                        status_text = f"S3: Lost ID {END_ARUCO_ID} timeout -> Hovering safely"
                        debug_detail = f"S3 Lost ID {END_ARUCO_ID} timeout, holding hover"

            elif current_state == 4:
                status_text = f"S4: Landed at ID {END_ARUCO_ID}. Lab 11 Complete!"
                debug_detail = "Mission Finished (State 4)"

            if manual_hold:
                lr_speed, fwd_speed, up_speed, yaw_cmd = 0, 0, 0, 0
                status_text = "[HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land"

            rc_out = (lr_speed, fwd_speed, up_speed, yaw_cmd)
            draw_overlay(display_frame, tracks, plan, work_scale, rc_out, offset_tol_cfg)

            if now - last_debug_print >= DEBUG_LOG_INTERVAL:
                last_debug_print = now
                mode_str = "HLD" if manual_hold else ("DRY" if dry_run else ("FLY" if is_flying else "IDL"))
                print(
                    f"[{mode_str}|S{current_state}] {debug_detail} => "
                    f"RC(LR:{lr_speed:+d}, FB:{fwd_speed:+d}, UD:{up_speed:+d}, YAW:{yaw_cmd:+d})"
                )

            mode_tag = "HOLD" if manual_hold else ("DRY-RUN" if dry_run else ("FLYING" if is_flying else "IDLE"))
            kp, ki, kd = gains
            cv2.putText(
                display_frame,
                f"[{mode_tag}] State:{current_state} | Start:ID{START_ARUCO_ID} -> End:ID{END_ARUCO_ID} | PID:{kp:.2f}/{ki:.2f}/{kd:.3f}",
                (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2
            )
            cv2.putText(
                display_frame, status_text,
                (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2
            )
            cv2.putText(
                display_frame,
                f"RC:[LR:{lr_speed}, FB:{fwd_speed}, UD:{up_speed}, YAW:{yaw_cmd}] H:{height_cm}cm ToF:{tof_cm}cm Yaw:{curr_yaw}",
                (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 255), 2
            )

            if recording_on:
                ids_str = ",".join(str(int(x)) for x in ids.flatten()) if ids is not None else ""
                if plan is not None and plan.anchor is not None:
                    ax_val = f"{plan.anchor[0]:.1f}"
                    ay_val = f"{plan.anchor[1]:.1f}"
                    wc_x = work_mask.shape[1] / 2.0
                    wc_y = work_mask.shape[0] / 2.0
                    off_val = f"{math.hypot(plan.anchor[0] - wc_x, plan.anchor[1] - wc_y):.1f}"
                else:
                    ax_val, ay_val, off_val = "", "", ""
                recorder.record(
                    display_frame,
                    work_mask,
                    {
                        "mode": mode_tag,
                        "state": current_state,
                        "status": plan.status if plan is not None else status_text,
                        "tracks_n": len(tracks),
                        "ids_seen": ids_str,
                        "lr": lr_speed,
                        "fb": fwd_speed,
                        "ud": up_speed,
                        "yaw": yaw_cmd,
                        "height_cm": height_cm,
                        "tof_cm": tof_cm,
                        "curr_yaw": curr_yaw,
                        "wall_yaw": wall_yaw,
                        "cross_err": plan.cross_error if plan is not None else 0.0,
                        "corr": plan.correction if plan is not None else 0.0,
                        "anchor_x": ax_val,
                        "anchor_y": ay_val,
                        "offset_px": off_val,
                        "locked_fork": follower.locked_fork or "",
                        "thresh": thresh_val,
                        "morph": morph_size,
                        "cruise_spd": cruise_spd_cfg,
                        "slow_spd": slow_spd_cfg,
                        "offset_tol": offset_tol_cfg,
                        "aruco_pad_pct": aruco_pad_pct,
                    },
                )

            cv2.imshow("Lab11 v3 REC (Damped + SpurPrune + DistGuard)", display_frame)
            cv2.imshow("Binary Mask (Lab11 v3 REC)", work_mask)

            key = cv2.waitKey(1) & 0xFF
            if key != 255 and key != -1:
                if key == 27:
                    sync_emergency_land(drone)
                    break
                keyboard(drone, key, follower, aruco_pids)
            else:
                if is_flying and not dry_run and not is_busy_cmd and current_state < 4:
                    if now > manual_cmd_until:
                        if manual_hold:
                            drone.send_rc_control(0, 0, 0, 0)
                        else:
                            drone.send_rc_control(lr_speed, fwd_speed, up_speed, yaw_cmd)
                        last_rc_time = now

    except KeyboardInterrupt:
        sync_emergency_land(drone)
    finally:
        try:
            recorder.close()
        except Exception:
            pass
        try:
            drone.send_rc_control(0, 0, 0, 0)
        except Exception:
            pass
        try:
            drone.streamoff()
        except Exception:
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
