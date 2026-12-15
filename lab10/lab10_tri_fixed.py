import os
import cv2
import cv2.aruco as aruco
import numpy as np
import time
import math
import logging
import threading
from djitellopy import Tello

logging.getLogger("djitellopy").setLevel(logging.WARNING)

# ==========================================
# 三角形斜線賽道參數微調區 (ArUco ID 4) - Fixed 版
# ==========================================
ARUCO_ID = 4                 # 斜線賽道 ArUco ID
MARKER_LENGTH = 15.0         # ArUco 實際邊長 (cm)
WALL_TARGET_DIST = 95.0      # 起飛/降落對準牆上 ArUco 的目標距離 (cm)
MIN_LAND_DIST = 55.0         # 降落時離牆最小安全距離 (cm)
MIN_SAFE_TOF_CM = 35         # DOWN 段防撞地板 ToF 最低安全高度 (cm)

BLACK_THRESH = 63            # 現場實測二值化門檻
MORPH_KERNEL = 7             # 現場實測侵蝕/膨脹核大小

DIAG_LR_SPEED = 20           # 斜線段 (UP_RIGHT) 穩定向右速度
DIAG_UP_SPEED = 13           # 斜線段 (UP_RIGHT) 基準上升速度 (對應約 30~35° 斜線)
DIAG_UP_MIN = -5             # 允許壓回高度（移除原本 max(6) 限制，避免飛高於斜線後壓不回來）
DIAG_UP_MAX = 28             # 斜線段上升速度上限
DOWN_SPEED = 19              # 右側垂直線下降速度
LEFT_SPEED = 17              # 底部水平線向左回程速度

CENTER_KP = 0.12             # 帶狀置中比例增益
CENTER_KD = 0.015            # 帶狀置中微分阻尼
DIAG_KI = 0.025              # 斜線段微小積分項，自動補償現場斜率與 DiagUpSpd 偏差
DIAG_I_LIMIT = 240.0         # 積分上限 (0.025 * 240 = ±6 RC)
CENTER_DEADBAND = 16.0       # 誤差在 ±16 px 內不修正
CENTER_MAX = 16              # 置中修正最大調整量

# 投影帶與濾波參數
STRIP_HALF_RATIO = 0.12      # 直線/橫線中間帶半寬/半高 (0.38 ~ 0.62，總寬 24%，抗機身傾斜)
LINE_RUN_FILL = 0.55         # 直線/橫線：某欄/列在帶子裡至少 55% 是白才算貫穿
DIAG_STRIP_W = 0.05          # 斜線：畫面正中央窄直條寬度比例 (5%)
DIAG_RUN_FILL = 0.40         # 斜線：窄直條內每列至少 40% 是白才算
DIAG_MAX_RUN = 0.35          # 斜線：連續列超過畫面高 35% 視為垂直線而排除
ERR_SMOOTH = 0.5             # 置中誤差低通濾波
ERR_MISS_DECAY = 0.80        # 丟線時每幀誤差衰減倍率，避免永遠輸出舊誤差推離黑線
MISS_RESET_FRAMES = 10       # 連續幾幀找不到線則清除上次鎖定位置

CORNER_SLOW = 0.6            # 接近轉角時前進速度倍率
RECENTER_TIME = 0.6          # 剛轉完的前幾秒先用半速，讓置中先把線拉回中間

YAW_HOLD_KP = 1.5            # State 2 維持機身平行牆面的航向鎖定增益
CELL_FILL_THRESH = 0.08      # 九宮格單格黑線像素佔比門檻
BAND_EMPTY_THRESH = 0.025    # 整排邊帶低於此值才算「前方線條結束」

# 三段式路線表（取代脆弱的 MIN_LEAVE_TIME 總秒數判斷，避免飛太快漏看終點往左飛走）
ROUTE_SEGMENTS = [
    {"name": "UP_RIGHT", "dir": "UP_RIGHT", "min_time": 2.2, "next_idx": 1},
    {"name": "DOWN",     "dir": "DOWN",     "min_time": 2.0, "next_idx": 2},
    {"name": "LEFT_END", "dir": "LEFT",     "min_time": 0.6, "next_idx": None},
]

# 以下計數器在「影格去重 (~30 FPS)」後均代表真實影格數
ALIGN_CONFIRM_FRAMES = 8     # State 1 對齊需連續成立幾幀 (~0.27s)
LAND_CONFIRM_FRAMES = 8      # State 3 降落對齊需連續成立幾幀 (~0.27s)
TURN_CONFIRM_FRAMES = 3      # 轉角條件需連續成立幾幀 (~0.10s)
LOST_CORNER_FRAMES = 6       # 可轉角後畫面連續全空幾幀，判定衝過頭補轉 (~0.20s)

# 衝過頭全空補轉拉回參數
RECOVERY_PULL_SPEED = 8      # 補轉後輕微往回拉的速度
RECOVERY_MAX_TIME = 1.5      # 補轉拉回最長持續秒數

# 選配：線寬估測離牆距離參數 (僅用於 DOWN / LEFT 直線段，可在 Tuning 開關 WallHold)
WALL_HOLD_DEADBAND = 0.18
WALL_HOLD_MAX_RC = 6

MAX_PROCESS_HZ = 35.0        # 主迴圈處理上限頻率 (配合 Tello ~30 FPS)
MANUAL_CMD_HOLD_S = 0.18     # 手動 w/a/s/d 按鍵生效保留時間 (秒)
DEBUG_LOG_INTERVAL = 0.35    # 終端機定期印出遙測數據的間隔 (秒)

# ==========================================
# 全域狀態變數
# ==========================================
is_flying = False
is_busy_cmd = False
dry_run = False              # 按 [t] 切換地面模擬模式
manual_hold = False          # 按 [3] 急停鎖定懸停；按 [g] 恢復自動控制
manual_cmd_until = 0.0       # 手動按鍵期間避免自動 RC 覆蓋

current_state = 0
segment_idx = 0
move_dir = ROUTE_SEGMENTS[0]["dir"]
track_start_time = 0.0
segment_start_time = 0.0
diag_segment_duration = 5.0  # 記錄 UP_RIGHT 段實際耗時，作為 DOWN 段最低時間參考
target_reached_counter = 0
turn_counter = 0
lost_line_counter = 0
wall_yaw = 0.0

last_diag_y = None
last_vline_x = None
last_hline_y = None
miss_diag_frames = 0
miss_vline_frames = 0
miss_hline_frames = 0
err_diag_f = 0.0
err_x_f = 0.0
err_y_f = 0.0

# 衝過頭補轉狀態
recovery_prev_dir = None
recovery_until = 0.0

# 線寬牆距基準 (px)
target_line_px = None
line_px_samples = []
line_px_filt = None

# State 3 丟失終點 ArUco 時的記憶位置
last_s3_x_err = 0.0
last_s3_y_err = 0.0
s3_lost_frames = 0

CELL_NAMES = ["TL", "TC", "TR", "ML", "MC", "MR", "BL", "BC", "BR"]


class SimplePID:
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


def safe_get(func, default=0):
    try:
        return func()
    except Exception:
        return default


def reset_line_tracking():
    global last_diag_y, last_vline_x, last_hline_y
    global miss_diag_frames, miss_vline_frames, miss_hline_frames
    global err_diag_f, err_x_f, err_y_f
    last_diag_y = None
    last_vline_x = None
    last_hline_y = None
    miss_diag_frames = 0
    miss_vline_frames = 0
    miss_hline_frames = 0
    err_diag_f = 0.0
    err_x_f = 0.0
    err_y_f = 0.0


def reset_wall_width_ref():
    global target_line_px, line_px_samples, line_px_filt
    target_line_px = None
    line_px_samples = []
    line_px_filt = None


def reset_all_pids(pids):
    for p in pids:
        p.reset()


def reset_mission_state(pids=None):
    global current_state, segment_idx, move_dir, target_reached_counter
    global turn_counter, lost_line_counter, recovery_prev_dir, recovery_until
    global s3_lost_frames, last_s3_x_err, last_s3_y_err
    current_state = 0
    segment_idx = 0
    move_dir = ROUTE_SEGMENTS[0]["dir"]
    target_reached_counter = 0
    turn_counter = 0
    lost_line_counter = 0
    recovery_prev_dir = None
    recovery_until = 0.0
    s3_lost_frames = 0
    last_s3_x_err = 0.0
    last_s3_y_err = 0.0
    reset_line_tracking()
    reset_wall_width_ref()
    if pids is not None:
        reset_all_pids(pids)


def async_takeoff(drone, pids):
    global is_flying, is_busy_cmd, manual_hold
    if is_busy_cmd or is_flying:
        print(f"[WARN] 忽略起飛指令 (is_busy_cmd={is_busy_cmd}, is_flying={is_flying})")
        return
    is_busy_cmd = True
    try:
        manual_hold = False
        reset_mission_state(pids)
        print("[CMD] 發送 takeoff 指令中...")
        drone.takeoff()
        reset_mission_state(pids)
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


def switch_segment(next_idx, active_names, seg_elapsed, line_pids, reason="轉角偵測", is_overshoot=False):
    global segment_idx, move_dir, segment_start_time, turn_counter, lost_line_counter
    global diag_segment_duration, recovery_prev_dir, recovery_until

    old_cfg = ROUTE_SEGMENTS[segment_idx]
    new_cfg = ROUTE_SEGMENTS[next_idx]
    old_dir = old_cfg["dir"]
    new_dir = new_cfg["dir"]

    reset_all_pids(line_pids)
    reset_line_tracking()
    reset_wall_width_ref()

    if old_dir == "UP_RIGHT" and new_dir == "DOWN" and seg_elapsed >= 2.5:
        diag_segment_duration = seg_elapsed
        print(
            f"\n[TURN >>>] ({reason}) {old_cfg['name']} -> {new_cfg['name']} "
            f"| 本段耗時:{seg_elapsed:.2f}s (更新斜線基準時間) | 亮格:{active_names}\n"
        )
    else:
        print(
            f"\n[TURN >>>] ({reason}) {old_cfg['name']} -> {new_cfg['name']} "
            f"| 本段耗時:{seg_elapsed:.2f}s | 亮格:{active_names}\n"
        )

    segment_idx = next_idx
    move_dir = new_dir
    segment_start_time = time.time()
    turn_counter = 0
    lost_line_counter = 0

    if is_overshoot:
        recovery_prev_dir = old_dir
        recovery_until = time.time() + RECOVERY_MAX_TIME
    else:
        recovery_prev_dir = None
        recovery_until = 0.0


def keyboard(drone, key, pids):
    global dry_run, manual_hold, manual_cmd_until, current_state, segment_idx, move_dir
    global track_start_time, segment_start_time, turn_counter, lost_line_counter
    global wall_yaw, target_reached_counter

    fb_speed = 40
    lf_speed = 40
    ud_speed = 45
    degree = 45

    if key == ord("1"):
        threading.Thread(target=async_takeoff, args=(drone, pids), daemon=True).start()
    elif key == ord("2"):
        threading.Thread(target=async_land, args=(drone,), daemon=True).start()
    elif key == ord("3"):
        manual_hold = True
        manual_cmd_until = 0.0
        drone.send_rc_control(0, 0, 0, 0)
        print("[MANUAL] Emergency Hover Stop! 已鎖定懸停 (RC=0,0,0,0)，按 [g] 恢復自動控制或 [2] 降落")
    elif key == ord("g"):
        if manual_hold:
            manual_hold = False
            reset_all_pids(pids)
            print("[INFO] 已解除懸停鎖定，恢復自動控制")
    elif key == ord("t"):
        dry_run = not dry_run
        manual_hold = False
        reset_mission_state(pids)
        print(f"\n[TEST] 地面模擬模式 (Dry-Run): {'開啟' if dry_run else '關閉'}\n")
    elif key == ord("r"):
        manual_hold = False
        reset_mission_state(pids)
        print("[INFO] State reset to 0, Segment reset to UP_RIGHT")
    elif key == ord("n"):
        current_state = min(4, current_state + 1)
        target_reached_counter = 0
        reset_all_pids(pids)
        if current_state == 2:
            now = time.time()
            manual_hold = False
            segment_idx = 0
            move_dir = ROUTE_SEGMENTS[0]["dir"]
            track_start_time = now
            segment_start_time = now
            turn_counter = 0
            lost_line_counter = 0
            wall_yaw = float(safe_get(drone.get_yaw, 0))
            reset_line_tracking()
            reset_wall_width_ref()
        print(f"[MANUAL] Forced jump to STATE {current_state} (wall_yaw={wall_yaw:.1f}°)")
    elif key == ord("b"):
        current_state = max(0, current_state - 1)
        target_reached_counter = 0
        reset_all_pids(pids)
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


def get_marker_pose(corners, ids, target_id, marker_length, intrinsic, distortion):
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


def preprocess_wall_line(gray, corners, thresh_val, morph_size, adapt_mode=0):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    if adapt_mode == 1:
        adapt = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 61, 22
        )
        _, dark_gate = cv2.threshold(blur, min(255, thresh_val + 45), 255, cv2.THRESH_BINARY_INV)
        mask = cv2.bitwise_and(adapt, dark_gate)
    else:
        _, mask = cv2.threshold(blur, thresh_val, 255, cv2.THRESH_BINARY_INV)

    if corners is not None:
        for c in corners:
            pts = c[0].astype(np.int32)
            x, y, w, h = cv2.boundingRect(pts)
            pad = 15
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
    return mask


def find_line_in_band(band, axis, prev_pos, fill_ratio=LINE_RUN_FILL, max_run=None, prefer="center"):
    """用投影找貫穿帶子的線，同時回傳 (中心座標, 線段寬度px)。"""
    length = band.shape[axis]
    proj = np.count_nonzero(band, axis=axis)
    idx = np.flatnonzero(proj >= fill_ratio * length)
    if idx.size == 0:
        return None, None
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    if max_run is not None:
        runs = [r for r in runs if len(r) <= max_run]
        if not runs:
            return None, None

    if prev_pos is not None:
        best_run = min(runs, key=lambda r: abs(float(r.mean()) - prev_pos))
    elif prefer == "first":
        best_run = min(runs, key=lambda r: float(r.mean()))
    else:
        mid = len(proj) / 2.0
        best_run = min(runs, key=lambda r: abs(float(r.mean()) - mid))

    return float(best_run.mean()), float(len(best_run))


def analyze_nine_grid_and_strips(mask, display_frame):
    """
    九宮格索引:
      0(TL)  1(TC)  2(TR)
      3(ML)  4(MC)  5(MR)
      6(BL)  7(BC)  8(BR)
    """
    global last_diag_y, last_vline_x, last_hline_y
    global miss_diag_frames, miss_vline_frames, miss_hline_frames

    h, w = mask.shape
    margin_x = int(w * 0.125)
    margin_y = int(h * 0.125)
    roi_w = w - 2 * margin_x
    roi_h = h - 2 * margin_y
    cw, ch = roi_w // 3, roi_h // 3

    ratios = []
    active = []
    active_names = []

    for r in range(3):
        for c in range(3):
            idx = r * 3 + c
            x1 = margin_x + c * cw
            y1 = margin_y + r * ch
            x2 = x1 + cw
            y2 = y1 + ch

            cell = mask[y1:y2, x1:x2]
            fill_ratio = cv2.countNonZero(cell) / float(cw * ch)
            is_on = fill_ratio >= CELL_FILL_THRESH
            ratios.append(fill_ratio)
            active.append(is_on)
            if is_on:
                active_names.append(CELL_NAMES[idx])

            color = (0, 0, 255) if is_on else (120, 120, 120)
            thickness = 2 if is_on else 1
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(
                display_frame, f"{CELL_NAMES[idx]}:{fill_ratio:.2f}",
                (x1 + 4, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1
            )

    top_band = (ratios[0] + ratios[1] + ratios[2]) / 3.0
    bottom_band = (ratios[6] + ratios[7] + ratios[8]) / 3.0
    left_band = (ratios[0] + ratios[3] + ratios[6]) / 3.0
    right_band = (ratios[2] + ratios[5] + ratios[8]) / 3.0
    bands = (top_band, bottom_band, left_band, right_band)

    # 1. 斜線 (UP_RIGHT)：畫面正中央窄直條，找斜線經過中央的高度 y
    sw = max(8, int(w * DIAG_STRIP_W))
    d_x1 = w // 2 - sw // 2
    d_x2 = d_x1 + sw
    cv2.rectangle(display_frame, (d_x1, 0), (d_x2, h - 1), (0, 255, 255), 1)
    diag_err_y = None
    dy, _ = find_line_in_band(
        mask[:, d_x1:d_x2], axis=1, prev_pos=last_diag_y,
        fill_ratio=DIAG_RUN_FILL, max_run=int(h * DIAG_MAX_RUN), prefer="first"
    )
    if dy is not None:
        last_diag_y = dy
        miss_diag_frames = 0
        diag_err_y = (h / 2.0) - dy
        cv2.circle(display_frame, (w // 2, int(dy)), 6, (0, 255, 255), -1)
    else:
        miss_diag_frames += 1
        if miss_diag_frames >= MISS_RESET_FRAMES:
            last_diag_y = None

    # 2. 垂直線 (DOWN 與右上頂點偵測)：中間 24% 橫條
    h_band_y1 = int(h * (0.5 - STRIP_HALF_RATIO))
    h_band_y2 = int(h * (0.5 + STRIP_HALF_RATIO))
    strip_err_x = None
    vx_, width_x = find_line_in_band(mask[h_band_y1:h_band_y2, :], axis=0, prev_pos=last_vline_x)
    if vx_ is not None:
        last_vline_x = vx_
        miss_vline_frames = 0
        strip_err_x = vx_ - (w / 2.0)
        cv2.circle(display_frame, (int(vx_), (h_band_y1 + h_band_y2) // 2), 6, (255, 180, 0), -1)
    else:
        miss_vline_frames += 1
        if miss_vline_frames >= MISS_RESET_FRAMES:
            last_vline_x = None

    # 3. 水平線 (LEFT 與右下轉角偵測)：中間 24% 直條
    v_band_x1 = int(w * (0.5 - STRIP_HALF_RATIO))
    v_band_x2 = int(w * (0.5 + STRIP_HALF_RATIO))
    strip_err_y = None
    hy, width_y = find_line_in_band(mask[:, v_band_x1:v_band_x2], axis=1, prev_pos=last_hline_y)
    if hy is not None:
        last_hline_y = hy
        miss_hline_frames = 0
        strip_err_y = (h / 2.0) - hy
        cv2.circle(display_frame, ((v_band_x1 + v_band_x2) // 2, int(hy)), 6, (255, 0, 255), -1)
    else:
        miss_hline_frames += 1
        if miss_hline_frames >= MISS_RESET_FRAMES:
            last_hline_y = None

    cv2.drawMarker(display_frame, (w // 2, h // 2), (0, 255, 0), cv2.MARKER_CROSS, 18, 1)
    return active, active_names, ratios, bands, diag_err_y, strip_err_x, strip_err_y, width_x, width_y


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


def compute_wall_hold_fwd(curr_width_px, allow_update):
    """選配：僅在直線段 (DOWN/LEFT) 用黑線像素寬度維持離牆距離。"""
    global target_line_px, line_px_samples, line_px_filt
    if not allow_update or curr_width_px is None or curr_width_px < 6 or curr_width_px > 120:
        return 0

    if target_line_px is None:
        line_px_samples.append(curr_width_px)
        if len(line_px_samples) >= 8:
            target_line_px = float(np.median(line_px_samples))
            line_px_filt = target_line_px
            print(f"[INFO] 鎖定直線段牆距基準線寬 target_line_px={target_line_px:.1f} px")
        return 0

    if not (0.55 * target_line_px <= curr_width_px <= 1.65 * target_line_px):
        return 0

    line_px_filt = 0.85 * line_px_filt + 0.15 * curr_width_px
    rel_err = (target_line_px - line_px_filt) / target_line_px
    if abs(rel_err) <= WALL_HOLD_DEADBAND:
        return 0
    return int(max(-WALL_HOLD_MAX_RC, min(WALL_HOLD_MAX_RC, round(rel_err * 20.0))))


def main():
    global current_state, segment_idx, move_dir, track_start_time, segment_start_time
    global target_reached_counter, turn_counter, lost_line_counter, wall_yaw
    global err_diag_f, err_x_f, err_y_f, recovery_prev_dir, recovery_until
    global last_s3_x_err, last_s3_y_err, s3_lost_frames

    intrinsic, distortion = load_calibration()
    if intrinsic is None or distortion is None:
        print("[ERROR] 無法讀取 calibration_result.xml！")
        return

    # ArUco 對齊 PID：調大 deadband 並降低 min_output，避免在嚴格對齊區內震盪卡死
    x_pid = SimplePID(kp=0.50, ki=0.0, kd=0.05, min_output=6, max_output=25, deadband=4.5)
    y_pid = SimplePID(kp=0.65, ki=0.0, kd=0.05, min_output=6, max_output=25, deadband=4.5)
    z_pid = SimplePID(kp=0.80, ki=0.0, kd=0.05, min_output=6, max_output=25, deadband=5.0)
    yaw_pid = SimplePID(kp=1.8, ki=0.0, kd=0.05, min_output=6, max_output=25, deadband=4.0)

    # 斜線段專用 PID（帶微小 I 項自動補償現場斜率偏差）
    diag_pid = SimplePID(
        kp=CENTER_KP,
        ki=DIAG_KI,
        kd=CENTER_KD,
        min_output=0,
        max_output=CENTER_MAX,
        deadband=CENTER_DEADBAND,
        integral_limit=DIAG_I_LIMIT,
    )
    # 直線/橫線段置中 PID
    center_pid = SimplePID(
        kp=CENTER_KP,
        ki=0.0,
        kd=CENTER_KD,
        min_output=0,
        max_output=CENTER_MAX,
        deadband=CENTER_DEADBAND,
    )

    aruco_pids = [x_pid, y_pid, z_pid, yaw_pid]
    line_pids = [diag_pid, center_pid]
    all_pids = aruco_pids + line_pids

    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    parameters = aruco.DetectorParameters_create()

    cv2.namedWindow("Tuning")
    cv2.createTrackbar("BlackThresh", "Tuning", BLACK_THRESH, 150, lambda x: None)
    cv2.createTrackbar("MorphKernel", "Tuning", MORPH_KERNEL, 21, lambda x: None)
    cv2.createTrackbar("DiagUpSpd", "Tuning", DIAG_UP_SPEED, 25, lambda x: None)
    cv2.createTrackbar("AdaptBin", "Tuning", 0, 1, lambda x: None)
    cv2.createTrackbar("WallHold", "Tuning", 0, 1, lambda x: None)

    drone = Tello()
    drone.connect()
    print("=" * 72)
    print(f"[SYSTEM] Tello Connected | Battery: {safe_get(drone.get_battery)}% | Temp: {safe_get(drone.get_temperature)}°C")
    print("快捷鍵: [1]起飛 [2]降落 [3]急停鎖定 [g]恢復自動 [t]地面模擬 [r]重置 [n]跳狀態 [5]高度 [ESC]急降")
    print("=" * 72)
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

            # 影格去重 + 頻率節流：確保計數器、濾波與 PID 只對真實新影格更新
            if frame is None or frame is prev_frame or (now - last_process_time) < min_frame_dt:
                key = cv2.waitKey(5) & 0xFF
                if key != 255 and key != -1:
                    if key == 27:
                        sync_emergency_land(drone)
                        break
                    keyboard(drone, key, all_pids)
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
            h_img, w_img = gray.shape

            corners, ids, _ = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)
            if ids is not None:
                aruco.drawDetectedMarkers(display_frame, corners, ids)

            thresh_val = cv2.getTrackbarPos("BlackThresh", "Tuning")
            morph_size = cv2.getTrackbarPos("MorphKernel", "Tuning")
            diag_up_base = max(6, cv2.getTrackbarPos("DiagUpSpd", "Tuning"))
            adapt_mode = cv2.getTrackbarPos("AdaptBin", "Tuning")
            wall_hold_on = cv2.getTrackbarPos("WallHold", "Tuning")

            line_mask = preprocess_wall_line(gray, corners, thresh_val, morph_size, adapt_mode=adapt_mode)
            (
                active, active_names, ratios, bands,
                diag_err_y, strip_err_x, strip_err_y, width_x, width_y
            ) = analyze_nine_grid_and_strips(line_mask, display_frame)
            top_band, bottom_band, left_band, right_band = bands

            curr_yaw = safe_get(drone.get_yaw, 0)
            height_cm = safe_get(drone.get_height, 0)
            tof_cm = safe_get(drone.get_distance_tof, 999)

            lr_speed, fwd_speed, up_speed, yaw_cmd = 0, 0, 0, 0
            status_text = "Waiting..."
            debug_detail = ""

            # ==========================================================
            # State 0 & 1: 尋找並將 ID 4 穩定對齊至畫面中央
            # ==========================================================
            if current_state in (0, 1):
                found, rvec, tvec, x_err, y_err, dist, yaw_deg = get_marker_pose(
                    corners, ids, ARUCO_ID, MARKER_LENGTH, intrinsic, distortion
                )
                if found:
                    if current_state == 0:
                        target_reached_counter = 0
                        reset_all_pids(aruco_pids)
                        print(f"\n[STATE 0 -> 1] 偵測到 ArUco ID {ARUCO_ID} | 初始距離:{dist:.1f}cm | X:{x_err:.1f} | Y:{y_err:.1f}")
                    current_state = 1
                    aruco.drawAxis(display_frame, intrinsic, distortion, rvec, tvec, 10)
                    z_err = dist - WALL_TARGET_DIST
                    yaw_diff = (yaw_deg % 360.0) - 180.0

                    lr_speed = x_pid.update(x_err)
                    up_speed = y_pid.update(y_err)
                    fwd_speed = z_pid.update(z_err)
                    yaw_cmd = yaw_pid.update(yaw_diff)

                    ok_z = abs(z_err) <= 12.0
                    ok_x = abs(x_err) <= 9.0
                    ok_y = abs(y_err) <= 9.0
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
                        f"S1[Center ID:{ARUCO_ID}] Z:{dist:.0f} X:{x_err:+.1f} Y:{y_err:+.1f} "
                        f"Yaw:{yaw_diff:+.0f} ({target_reached_counter}/{ALIGN_CONFIRM_FRAMES})"
                    )
                    debug_detail = (
                        f"ID{ARUCO_ID} Found | Dist:{dist:.1f}(err:{z_err:+.1f},{'OK' if ok_z else 'NG'}) "
                        f"X:{x_err:+.1f}({'OK' if ok_x else 'NG'}) Y:{y_err:+.1f}({'OK' if ok_y else 'NG'}) "
                        f"YawDiff:{yaw_diff:+.1f}({'OK' if ok_yaw else 'NG'}) Cnt:{target_reached_counter}/{ALIGN_CONFIRM_FRAMES}"
                    )

                    if (is_flying or dry_run) and target_reached_counter >= ALIGN_CONFIRM_FRAMES:
                        target_reached_counter = 0
                        turn_counter = 0
                        lost_line_counter = 0
                        reset_all_pids(all_pids)
                        segment_idx = 0
                        move_dir = ROUTE_SEGMENTS[0]["dir"]
                        # 補償殘餘 yaw_diff，鎖定真正平行牆面的基準航向
                        wall_yaw = ((curr_yaw + yaw_diff + 180.0) % 360.0) - 180.0
                        track_start_time = now
                        segment_start_time = now
                        current_state = 2
                        recovery_prev_dir = None
                        recovery_until = 0.0
                        reset_line_tracking()
                        reset_wall_width_ref()
                        print(
                            f"\n[STATE 1 -> 2] ID {ARUCO_ID} 對齊完成！鎖定 wall_yaw={wall_yaw:.1f}° "
                            f"(curr={curr_yaw}°, diff={yaw_diff:+.1f}°), 開始沿斜線 UP_RIGHT 爬升\n"
                        )
                else:
                    target_reached_counter = max(0, target_reached_counter - 1)
                    detected_list = ids.flatten().tolist() if ids is not None else []
                    status_text = f"S{current_state}: Searching ArUco ID {ARUCO_ID}..."
                    debug_detail = f"Searching ID {ARUCO_ID} (目前畫面看到 IDs: {detected_list})"

            # ==========================================================
            # State 2: 三段式三角形追線 (UP_RIGHT -> DOWN -> LEFT_END)
            # ==========================================================
            elif current_state == 2:
                seg_cfg = ROUTE_SEGMENTS[segment_idx]
                seg_name = seg_cfg["name"]
                move_dir = seg_cfg["dir"]
                next_idx = seg_cfg["next_idx"]

                elapsed = now - track_start_time
                seg_elapsed = now - segment_start_time

                if move_dir == "DOWN":
                    min_seg_req = max(seg_cfg["min_time"], diag_segment_duration * 0.35)
                else:
                    min_seg_req = seg_cfg["min_time"]
                can_turn = (next_idx is not None) and (seg_elapsed >= min_seg_req)

                # 只有在最後一段 LEFT_END 看到終點 ArUco 才進入降落（不依賴總秒數 MIN_LEAVE_TIME）
                found_end, _, _, end_x_err, end_y_err, _, _ = get_marker_pose(
                    corners, ids, ARUCO_ID, MARKER_LENGTH, intrinsic, distortion
                )
                entering_s3 = False
                if found_end:
                    if next_idx is None and seg_elapsed >= seg_cfg["min_time"]:
                        print(
                            f"\n[STATE 2 -> 3] 於最後一段 {seg_name} 偵測到終點 ArUco ID {ARUCO_ID} "
                            f"(總飛行:{elapsed:.1f}s) -> 進入降落對齊\n"
                        )
                        reset_all_pids(aruco_pids)
                        target_reached_counter = 0
                        last_s3_x_err = end_x_err
                        last_s3_y_err = end_y_err
                        s3_lost_frames = 0
                        current_state = 3
                        entering_s3 = True
                        status_text = f"S2->S3 Brake for ID {ARUCO_ID}"
                        debug_detail = "Transitioning to State 3 (braking 1 frame)"
                    else:
                        if now - last_debug_print >= DEBUG_LOG_INTERVAL:
                            print(
                                f"[INFO] 看到 ID {ARUCO_ID} 但目前在 {seg_name} (SegT={seg_elapsed:.1f}s)，"
                                f"尚未到達終點段，忽略繼續追線"
                            )

                if not entering_s3:
                    # 1. IMU 航向角鎖定 (無雙重負號)
                    yaw_hold_err = ((wall_yaw - curr_yaw + 180.0) % 360.0) - 180.0
                    yaw_cmd = int(max(-20, min(20, round(yaw_hold_err * YAW_HOLD_KP))))

                    # 2. 誤差低通濾波；丟線時平緩衰減回 0，避免舊誤差永遠把飛機推偏
                    if diag_err_y is not None:
                        err_diag_f = ERR_SMOOTH * err_diag_f + (1.0 - ERR_SMOOTH) * diag_err_y
                    else:
                        err_diag_f *= ERR_MISS_DECAY
                        if abs(err_diag_f) < 1.0:
                            err_diag_f = 0.0

                    if strip_err_x is not None:
                        err_x_f = ERR_SMOOTH * err_x_f + (1.0 - ERR_SMOOTH) * strip_err_x
                    else:
                        err_x_f *= ERR_MISS_DECAY
                        if abs(err_x_f) < 1.0:
                            err_x_f = 0.0

                    if strip_err_y is not None:
                        err_y_f = ERR_SMOOTH * err_y_f + (1.0 - ERR_SMOOTH) * strip_err_y
                    else:
                        err_y_f *= ERR_MISS_DECAY
                        if abs(err_y_f) < 1.0:
                            err_y_f = 0.0

                    # 3. 接近轉角減速 & 剛轉完半速置中
                    if move_dir == "UP_RIGHT":
                        # 垂直線會從右側往中央靠近，排除畫面最左側的木紋暗縫
                        vline_approaching = (strip_err_x is not None) and (strip_err_x > -w_img * 0.20)
                        near_corner = can_turn and (vline_approaching or (right_band < BAND_EMPTY_THRESH * 2.0))
                    elif move_dir == "DOWN":
                        near_corner = can_turn and (bottom_band < BAND_EMPTY_THRESH * 2.0)
                    else:
                        near_corner = False

                    if seg_elapsed < RECENTER_TIME:
                        spd = 0.5
                    elif near_corner:
                        spd = CORNER_SLOW
                    else:
                        spd = 1.0

                    turn_cond = False
                    active_err = 0.0
                    center_out = 0
                    active_strip_found = False
                    active_width_px = None

                    if move_dir == "UP_RIGHT":
                        active_err = err_diag_f
                        active_strip_found = diag_err_y is not None
                        center_out = diag_pid.update(active_err)
                        lr_speed = int(round(DIAG_LR_SPEED * spd))
                        # 允許降到 DIAG_UP_MIN (-5)，飛高於斜線時可順利壓回，且 lr>0 絕不回頭
                        up_speed = int(round(max(DIAG_UP_MIN, min(DIAG_UP_MAX, diag_up_base + center_out)) * spd))

                        # 頂點判定：垂直線必須在畫面中央附近 (abs < 0.28w) 且右排已空
                        vertex_v2 = (
                            (strip_err_x is not None)
                            and (abs(strip_err_x) < w_img * 0.28)
                            and (right_band < BAND_EMPTY_THRESH)
                        )
                        vertex_reached = (top_band < BAND_EMPTY_THRESH) and (active[7] or active[8] or active[6])
                        slight_overshoot = (right_band < 0.015) and (top_band < 0.03) and (active[3] or active[6])
                        turn_cond = vertex_v2 or vertex_reached or slight_overshoot

                    elif move_dir == "DOWN":
                        up_speed = -int(round(DOWN_SPEED * spd))
                        active_err = err_x_f
                        active_strip_found = strip_err_x is not None
                        active_width_px = width_x
                        center_out = center_pid.update(active_err)
                        lr_speed = center_out
                        # 右下轉角：移除原本會誤觸的 active[4](MC)，只認往左的橫線訊號 (ML/TL 或投影橫線)
                        turn_cond = (bottom_band < BAND_EMPTY_THRESH) and (
                            (strip_err_y is not None and abs(strip_err_y) < h_img * 0.35)
                            or active[3]
                            or active[0]
                        )

                    elif move_dir == "LEFT":
                        lr_speed = -int(round(LEFT_SPEED * spd))
                        active_err = err_y_f
                        active_strip_found = strip_err_y is not None
                        active_width_px = width_y
                        center_out = center_pid.update(active_err)
                        up_speed = center_out
                        turn_cond = False

                    # 衝過頭全空補轉後的往回拉機制：直到重新抓到新線段或超時
                    if recovery_prev_dir is not None:
                        if active_strip_found or now >= recovery_until:
                            recovery_prev_dir = None
                        else:
                            if recovery_prev_dir == "UP_RIGHT":
                                lr_speed -= RECOVERY_PULL_SPEED
                            elif recovery_prev_dir == "DOWN":
                                up_speed += RECOVERY_PULL_SPEED

                    # 選配：僅在直線段 (DOWN/LEFT) 用線寬維持離牆距離（預設關閉，靠內建光流 fwd=0）
                    if wall_hold_on == 1 and move_dir in ("DOWN", "LEFT"):
                        allow_wall = (not near_corner) and (not turn_cond) and (recovery_prev_dir is None)
                        fwd_speed = compute_wall_hold_fwd(active_width_px, allow_wall)
                    else:
                        fwd_speed = 0

                    # 正在確認轉角時煞停，避免確認幀數期間衝過尖銳頂點或底角
                    if can_turn and turn_cond:
                        lr_speed = 0
                        up_speed = 0
                        center_out = 0

                    # DOWN 段防觸地安全下限
                    if move_dir == "DOWN" and 0 < tof_cm < MIN_SAFE_TOF_CM:
                        up_speed = max(0, up_speed)

                    if next_idx is not None:
                        if can_turn and turn_cond:
                            turn_counter += 1
                            next_name = ROUTE_SEGMENTS[next_idx]["name"]
                            print(
                                f"[TURN CHECK] 偵測到轉角 ({seg_name}->{next_name}) "
                                f"累積幀數: {turn_counter}/{TURN_CONFIRM_FRAMES} | 亮格:{active_names} | "
                                f"Bands(T:{top_band:.3f},B:{bottom_band:.3f},L:{left_band:.3f},R:{right_band:.3f})"
                            )
                            if turn_counter >= TURN_CONFIRM_FRAMES:
                                switch_segment(next_idx, active_names, seg_elapsed, line_pids, reason="轉角偵測")
                        else:
                            if turn_counter > 0:
                                print(
                                    f"[TURN RESET] 轉角條件中斷 (can_turn={can_turn}, "
                                    f"turn_cond={turn_cond}, 亮格={active_names})"
                                )
                            turn_counter = 0

                        if can_turn and len(active_names) == 0 and not active_strip_found:
                            lost_line_counter += 1
                            if lost_line_counter >= LOST_CORNER_FRAMES:
                                switch_segment(
                                    next_idx, active_names, seg_elapsed, line_pids,
                                    reason="飛過轉角全空補轉", is_overshoot=True
                                )
                        else:
                            lost_line_counter = 0

                    status_text = (
                        f"S2[{seg_name}] SegT:{seg_elapsed:.1f}/{min_seg_req:.1f}s | "
                        f"Err:{active_err:+.0f}->{center_out:+d} | Turn:{turn_counter}/{TURN_CONFIRM_FRAMES}"
                    )
                    debug_detail = (
                        f"Seg:{seg_name} SegT:{seg_elapsed:.1f}/{min_seg_req:.1f}s({'可轉' if can_turn else '鎖定'}) | "
                        f"Grid:{active_names} Bands(T:{top_band:.2f},B:{bottom_band:.2f},L:{left_band:.2f},R:{right_band:.2f}) | "
                        f"Err:{active_err:+.0f}->Out:{center_out:+d} | YawErr:{yaw_hold_err:+.1f}° H:{height_cm}cm ToF:{tof_cm}cm"
                    )

            # ==========================================================
            # State 3: 看到終點 ArUco ID 4，對準並確認安全牆距後垂直降落
            # ==========================================================
            elif current_state == 3:
                found, rvec, tvec, x_err, y_err, dist, yaw_deg = get_marker_pose(
                    corners, ids, ARUCO_ID, MARKER_LENGTH, intrinsic, distortion
                )
                if found:
                    s3_lost_frames = 0
                    last_s3_x_err = x_err
                    last_s3_y_err = y_err
                    aruco.drawAxis(display_frame, intrinsic, distortion, rvec, tvec, 10)
                    z_err = dist - WALL_TARGET_DIST
                    yaw_diff = (yaw_deg % 360.0) - 180.0

                    lr_speed = x_pid.update(x_err)
                    up_speed = y_pid.update(y_err)
                    fwd_speed = z_pid.update(z_err)
                    yaw_cmd = yaw_pid.update(yaw_diff)

                    is_centered = (
                        (abs(x_err) <= 9.0)
                        and (abs(y_err) <= 9.0)
                        and (abs(z_err) <= 12.0)
                        and (dist >= MIN_LAND_DIST)
                    )
                    if is_centered:
                        target_reached_counter = min(LAND_CONFIRM_FRAMES, target_reached_counter + 1)
                    else:
                        target_reached_counter = max(0, target_reached_counter - 1)

                    status_text = (
                        f"S3[Align Land ID:{ARUCO_ID}] Z:{dist:.0f} X:{x_err:+.1f} Y:{y_err:+.1f} "
                        f"({target_reached_counter}/{LAND_CONFIRM_FRAMES})"
                    )
                    debug_detail = (
                        f"End ID{ARUCO_ID} | Dist:{dist:.1f} X:{x_err:+.1f} Y:{y_err:+.1f} "
                        f"LandCnt:{target_reached_counter}/{LAND_CONFIRM_FRAMES}"
                    )

                    if (is_flying or dry_run) and target_reached_counter >= LAND_CONFIRM_FRAMES:
                        current_state = 4
                        if dry_run:
                            print(f"\n[DRY-RUN] 到達終點 ID {ARUCO_ID}，模擬降落完成！\n")
                        else:
                            print(f"\n[STATE 3 -> 4] 到達終點 ID {ARUCO_ID}，執行降落！\n")
                            threading.Thread(target=async_land, args=(drone,), daemon=True).start()
                else:
                    s3_lost_frames += 1
                    target_reached_counter = max(0, target_reached_counter - 1)
                    if s3_lost_frames <= 45:
                        if abs(last_s3_x_err) > 5.0:
                            lr_speed = 10 if last_s3_x_err > 0 else -10
                        if abs(last_s3_y_err) > 5.0:
                            up_speed = 10 if last_s3_y_err > 0 else -10
                        if s3_lost_frames >= 15:
                            fwd_speed = -6
                        status_text = f"S3: Re-acquiring ID {ARUCO_ID} ({s3_lost_frames}/45)..."
                        debug_detail = (
                            f"S3 Lost ID {ARUCO_ID} ({s3_lost_frames}/45), "
                            f"last(X:{last_s3_x_err:+.1f}, Y:{last_s3_y_err:+.1f})"
                        )
                    else:
                        lr_speed, fwd_speed, up_speed, yaw_cmd = 0, 0, 0, 0
                        status_text = f"S3: Lost ID {ARUCO_ID} timeout -> Hovering safely"
                        debug_detail = f"S3 Lost ID {ARUCO_ID} timeout, holding hover"

            elif current_state == 4:
                status_text = "S4: Landed. Triangle Track Complete!"
                debug_detail = "Mission Finished (State 4)"

            if manual_hold:
                lr_speed, fwd_speed, up_speed, yaw_cmd = 0, 0, 0, 0
                status_text = "[HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land"

            if now - last_debug_print >= DEBUG_LOG_INTERVAL:
                last_debug_print = now
                mode_str = "HLD" if manual_hold else ("DRY" if dry_run else ("FLY" if is_flying else "IDL"))
                print(
                    f"[{mode_str}|S{current_state}] {debug_detail} => "
                    f"RC(LR:{lr_speed:+d}, FB:{fwd_speed:+d}, UD:{up_speed:+d}, YAW:{yaw_cmd:+d})"
                )

            mode_tag = "HOLD" if manual_hold else ("DRY-RUN" if dry_run else ("FLYING" if is_flying else "IDLE"))
            seg_label = ROUTE_SEGMENTS[segment_idx]["name"]
            cv2.putText(
                display_frame,
                f"[{mode_tag}] State:{current_state} | Tri(ID {ARUCO_ID}) | Seg:{seg_label} | Active:{','.join(active_names)}",
                (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 200, 0), 2
            )
            cv2.putText(
                display_frame, status_text,
                (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 2
            )
            cv2.putText(
                display_frame,
                f"RC:[LR:{lr_speed}, FB:{fwd_speed}, UD:{up_speed}, YAW:{yaw_cmd}] H:{height_cm}cm ToF:{tof_cm}cm Yaw:{curr_yaw}",
                (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2
            )

            cv2.imshow("Lab10 Triangle Line Follower (Fixed)", display_frame)
            cv2.imshow("Binary Mask (No Wood Grain)", line_mask)

            key = cv2.waitKey(1) & 0xFF
            if key != 255 and key != -1:
                if key == 27:
                    sync_emergency_land(drone)
                    break
                keyboard(drone, key, all_pids)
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
