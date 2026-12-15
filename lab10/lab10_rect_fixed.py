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
# 長方形賽道參數微調區 (ArUco ID 2) - Fixed 版
# ==========================================
ARUCO_ID = 2                 # 長方形賽道 ArUco ID
MARKER_LENGTH = 15.0         # ArUco 實際邊長 (cm)
WALL_TARGET_DIST = 95.0      # 起飛/降落對準牆上 ArUco 的目標距離 (cm)
MIN_LAND_DIST = 55.0         # 降落時離牆最小安全距離 (cm)
MIN_SAFE_TOF_CM = 35         # DOWN 段防撞地板 ToF 最低安全高度 (cm)

BLACK_THRESH = 63            # 現場實測二值化門檻
MORPH_KERNEL = 7             # 現場實測侵蝕/膨脹核大小

LINE_SPEED = 17              # 沿黑線巡航主速度
CORNER_SPEED = 10            # 接近轉角時降速，減少衝過頭
RECENTER_TIME = 0.6          # 剛轉完的前幾秒先用半速，讓側向修正把線拉回中間

CENTER_KP = 0.12             # 帶狀置中比例增益
CENTER_KD = 0.015            # 帶狀置中微分阻尼
CENTER_DEADBAND = 18.0       # 誤差在 ±18 px 內不修正
CENTER_MAX = 20              # 置中修正最大速度上限

YAW_HOLD_KP = 1.5            # State 2 維持機身平行牆面的航向鎖定增益
CELL_FILL_THRESH = 0.08      # 九宮格單格黑線像素佔比門檻
BAND_EMPTY_THRESH = 0.025    # 整排邊帶 (三格合併) 低於此值才算「前方線條結束」

# 航段路線表（取代脆弱的 MIN_LEAVE_TIME 總秒數判斷，且支援第一段較短的 RIGHT）
ROUTE_SEGMENTS = [
    {"name": "RIGHT_START", "dir": "RIGHT", "min_time": 1.2, "next_idx": 1},
    {"name": "UP",          "dir": "UP",    "min_time": 2.5, "next_idx": 2},
    {"name": "LEFT",        "dir": "LEFT",  "min_time": 2.5, "next_idx": 3},
    {"name": "DOWN",        "dir": "DOWN",  "min_time": 2.0, "next_idx": 4},
    {"name": "RIGHT_END",   "dir": "RIGHT", "min_time": 0.6, "next_idx": None},
]

# 以下計數器在「影格去重 (~30 FPS)」後均代表真實影格數
ALIGN_CONFIRM_FRAMES = 8     # State 1 對齊需連續成立幾幀 (~0.27s)
LAND_CONFIRM_FRAMES = 8      # State 3 降落對齊需連續成立幾幀 (~0.27s)
TURN_CONFIRM_FRAMES = 3      # 轉角條件需連續成立幾幀 (~0.10s)
LOST_CORNER_FRAMES = 6       # 可轉角後畫面連續全空幾幀，判定衝過頭補轉 (~0.20s)

# 投影帶與濾波參數
STRIP_HALF_RATIO = 0.12      # 中間帶半寬/半高比例 (0.38 ~ 0.62，總寬 24%，抗機身傾斜)
LINE_RUN_FILL = 0.55         # 欄/列在帶子裡至少 55% 是白的才算線穿過
ERR_SMOOTH = 0.5             # 置中誤差低通濾波
ERR_MISS_DECAY = 0.80        # 丟線時每幀誤差衰減倍率，避免永遠輸出舊誤差推離黑線
MISS_RESET_FRAMES = 10       # 連續幾幀找不到線則清除上次鎖定位置

# 衝過頭全空補轉拉回參數
RECOVERY_PULL_SPEED = 8      # 補轉後輕微往回拉的速度，避免在空白牆面平行直飛
RECOVERY_MAX_TIME = 1.5      # 補轉拉回最長持續秒數

# 選配：線寬估測離牆距離參數 (可在 Tuning 視窗開關 WallHold)
WALL_HOLD_DEADBAND = 0.18    # 線寬變化超過 ±18% 才微調前後
WALL_HOLD_MAX_RC = 6         # 前後距離微調最大速度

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
up_segment_duration = 6.5    # 記錄 UP 段實際飛行秒數，作為 DOWN 段最低時間參考
target_reached_counter = 0
turn_counter = 0
lost_line_counter = 0
wall_yaw = 0.0

last_line_x = None
last_line_y = None
miss_x_frames = 0
miss_y_frames = 0
err_x_filt = 0.0
err_y_filt = 0.0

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
    global last_line_x, last_line_y, miss_x_frames, miss_y_frames, err_x_filt, err_y_filt
    last_line_x = None
    last_line_y = None
    miss_x_frames = 0
    miss_y_frames = 0
    err_x_filt = 0.0
    err_y_filt = 0.0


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


def switch_segment(next_idx, active_names, seg_elapsed, center_pid, reason="轉角偵測", is_overshoot=False):
    global segment_idx, move_dir, segment_start_time, turn_counter, lost_line_counter
    global up_segment_duration, recovery_prev_dir, recovery_until

    old_cfg = ROUTE_SEGMENTS[segment_idx]
    new_cfg = ROUTE_SEGMENTS[next_idx]
    old_dir = old_cfg["dir"]
    new_dir = new_cfg["dir"]

    center_pid.reset()
    reset_line_tracking()

    if old_dir == "UP" and new_dir == "LEFT" and seg_elapsed >= 3.5:
        up_segment_duration = seg_elapsed
        print(
            f"\n[TURN >>>] ({reason}) {old_cfg['name']} -> {new_cfg['name']} "
            f"| 本段耗時:{seg_elapsed:.2f}s (更新上升基準時間) | 亮格:{active_names}\n"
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
        print("[INFO] State reset to 0, Segment reset to RIGHT_START")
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
        # 抗亮暗不均：局部自適應二值化 AND 絕對亮度上限，避免淡灰陰影誤判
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


def find_line_in_band(band, axis, prev_pos, fill_ratio=LINE_RUN_FILL):
    """用投影找貫穿帶子的線，同時回傳 (中心座標, 線段寬度px)。"""
    length = band.shape[axis]
    proj = np.count_nonzero(band, axis=axis)
    idx = np.flatnonzero(proj >= fill_ratio * length)
    if idx.size == 0:
        return None, None
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    target = prev_pos if prev_pos is not None else len(proj) / 2.0
    best_run = min(runs, key=lambda r: abs(float(r.mean()) - target))
    return float(best_run.mean()), float(len(best_run))


def analyze_nine_grid_and_strips(mask, display_frame):
    """
    九宮格索引:
      0(TL)  1(TC)  2(TR)
      3(ML)  4(MC)  5(MR)
      6(BL)  7(BC)  8(BR)
    """
    global last_line_x, last_line_y, miss_x_frames, miss_y_frames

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

    # 青色點 (strip_err_x)：中間 24% 橫條裡「直的線」的 x -> UP / DOWN 左右置中
    h_band_y1 = int(h * (0.5 - STRIP_HALF_RATIO))
    h_band_y2 = int(h * (0.5 + STRIP_HALF_RATIO))
    horiz_strip = mask[h_band_y1:h_band_y2, :]
    strip_err_x = None
    lx, width_x = find_line_in_band(horiz_strip, axis=0, prev_pos=last_line_x)
    if lx is not None:
        last_line_x = lx
        miss_x_frames = 0
        strip_err_x = lx - (w / 2.0)
        cv2.circle(display_frame, (int(lx), (h_band_y1 + h_band_y2) // 2), 6, (255, 255, 0), -1)
    else:
        miss_x_frames += 1
        if miss_x_frames >= MISS_RESET_FRAMES:
            last_line_x = None

    # 粉紅點 (strip_err_y)：中間 24% 直條裡「橫的線」的 y -> RIGHT / LEFT 上下置中
    v_band_x1 = int(w * (0.5 - STRIP_HALF_RATIO))
    v_band_x2 = int(w * (0.5 + STRIP_HALF_RATIO))
    vert_strip = mask[:, v_band_x1:v_band_x2]
    strip_err_y = None
    ly, width_y = find_line_in_band(vert_strip, axis=1, prev_pos=last_line_y)
    if ly is not None:
        last_line_y = ly
        miss_y_frames = 0
        strip_err_y = (h / 2.0) - ly
        cv2.circle(display_frame, ((v_band_x1 + v_band_x2) // 2, int(ly)), 6, (255, 0, 255), -1)
    else:
        miss_y_frames += 1
        if miss_y_frames >= MISS_RESET_FRAMES:
            last_line_y = None

    cv2.drawMarker(display_frame, (w // 2, h // 2), (0, 255, 0), cv2.MARKER_CROSS, 18, 1)
    return active, active_names, ratios, bands, strip_err_x, strip_err_y, width_x, width_y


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
    """選配：用黑線像素寬度變化維持離牆距離（寬度變大=太近->後退；變小=太遠->前進）。"""
    global target_line_px, line_px_samples, line_px_filt
    if not allow_update or curr_width_px is None or curr_width_px < 6 or curr_width_px > 120:
        return 0

    if target_line_px is None:
        line_px_samples.append(curr_width_px)
        if len(line_px_samples) >= 8:
            target_line_px = float(np.median(line_px_samples))
            line_px_filt = target_line_px
            print(f"[INFO] 鎖定牆距基準線寬 target_line_px={target_line_px:.1f} px")
        return 0

    # 排除轉角或雜訊導致的異常線寬突變
    if not (0.55 * target_line_px <= curr_width_px <= 1.65 * target_line_px):
        return 0

    line_px_filt = 0.85 * line_px_filt + 0.15 * curr_width_px
    rel_err = (target_line_px - line_px_filt) / target_line_px  # >0 表示線變細(偏遠) -> 前進
    if abs(rel_err) <= WALL_HOLD_DEADBAND:
        return 0
    return int(max(-WALL_HOLD_MAX_RC, min(WALL_HOLD_MAX_RC, round(rel_err * 20.0))))


def main():
    global current_state, segment_idx, move_dir, track_start_time, segment_start_time
    global target_reached_counter, turn_counter, lost_line_counter, wall_yaw
    global err_x_filt, err_y_filt, recovery_prev_dir, recovery_until
    global last_s3_x_err, last_s3_y_err, s3_lost_frames

    intrinsic, distortion = load_calibration()
    if intrinsic is None or distortion is None:
        print("[ERROR] 無法讀取 calibration_result.xml！")
        return

    # ArUco 對齊 PID：調大 deadband 並降低 min_output，避免在目標區內來回震盪
    x_pid = SimplePID(kp=0.45, ki=0.0, kd=0.05, min_output=6, max_output=25, deadband=4.5)
    y_pid = SimplePID(kp=0.60, ki=0.0, kd=0.05, min_output=6, max_output=25, deadband=4.5)
    z_pid = SimplePID(kp=0.80, ki=0.0, kd=0.05, min_output=6, max_output=25, deadband=5.0)
    yaw_pid = SimplePID(kp=1.8, ki=0.0, kd=0.05, min_output=6, max_output=25, deadband=4.0)

    center_pid = SimplePID(
        kp=CENTER_KP,
        ki=0.0,
        kd=CENTER_KD,
        min_output=0,
        max_output=CENTER_MAX,
        deadband=CENTER_DEADBAND,
    )
    all_pids = [x_pid, y_pid, z_pid, yaw_pid, center_pid]
    aruco_pids = [x_pid, y_pid, z_pid, yaw_pid]

    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    parameters = aruco.DetectorParameters_create()

    cv2.namedWindow("Tuning")
    cv2.createTrackbar("BlackThresh", "Tuning", BLACK_THRESH, 150, lambda x: None)
    cv2.createTrackbar("MorphKernel", "Tuning", MORPH_KERNEL, 21, lambda x: None)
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
            adapt_mode = cv2.getTrackbarPos("AdaptBin", "Tuning")
            wall_hold_on = cv2.getTrackbarPos("WallHold", "Tuning")

            line_mask = preprocess_wall_line(gray, corners, thresh_val, morph_size, adapt_mode=adapt_mode)
            active, active_names, ratios, bands, strip_err_x, strip_err_y, width_x, width_y = (
                analyze_nine_grid_and_strips(line_mask, display_frame)
            )
            top_band, bottom_band, left_band, right_band = bands

            curr_yaw = safe_get(drone.get_yaw, 0)
            height_cm = safe_get(drone.get_height, 0)
            tof_cm = safe_get(drone.get_distance_tof, 999)

            lr_speed, fwd_speed, up_speed, yaw_cmd = 0, 0, 0, 0
            status_text = "Waiting..."
            debug_detail = ""

            # ==========================================================
            # State 0 & 1: 尋找並對準牆上 ArUco ID 2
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
                    ok_x = abs(x_err) <= 12.0
                    ok_y = abs(y_err) <= 12.0
                    ok_yaw = abs(yaw_diff) <= 8.0
                    is_aligned = ok_z and ok_x and ok_y and ok_yaw

                    # 只有在起飛後或乾跑模式下才累積計數器，避免起飛前就數滿跳過對齊
                    if is_flying or dry_run:
                        if is_aligned:
                            target_reached_counter = min(ALIGN_CONFIRM_FRAMES, target_reached_counter + 1)
                        else:
                            target_reached_counter = max(0, target_reached_counter - 1)
                    else:
                        target_reached_counter = 0

                    status_text = (
                        f"S1[Align] Z:{dist:.0f} X:{x_err:+.0f} Y:{y_err:+.0f} "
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
                            f"\n[STATE 1 -> 2] ArUco ID {ARUCO_ID} 對齊完成！鎖定基準 wall_yaw={wall_yaw:.1f}° "
                            f"(curr={curr_yaw}°, diff={yaw_diff:+.1f}°), 開始 {ROUTE_SEGMENTS[0]['name']}\n"
                        )
                else:
                    target_reached_counter = max(0, target_reached_counter - 1)
                    detected_list = ids.flatten().tolist() if ids is not None else []
                    status_text = f"S{current_state}: Searching ArUco ID {ARUCO_ID}..."
                    debug_detail = f"Searching ID {ARUCO_ID} (目前畫面看到 IDs: {detected_list})"

            # ==========================================================
            # State 2: 五段式長方形追線 (RIGHT_START -> UP -> LEFT -> DOWN -> RIGHT_END)
            # ==========================================================
            elif current_state == 2:
                seg_cfg = ROUTE_SEGMENTS[segment_idx]
                seg_name = seg_cfg["name"]
                move_dir = seg_cfg["dir"]
                next_idx = seg_cfg["next_idx"]

                elapsed = now - track_start_time
                seg_elapsed = now - segment_start_time

                if move_dir == "DOWN":
                    min_seg_req = max(seg_cfg["min_time"], up_segment_duration * 0.45)
                else:
                    min_seg_req = seg_cfg["min_time"]
                can_turn = (next_idx is not None) and (seg_elapsed >= min_seg_req)

                # 只有在最後一段 RIGHT_END 才允許進入終點降落（不依賴總秒數）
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
                    # 1. IMU 航向角鎖定 (單一正負號，無雙重負號)
                    yaw_hold_err = ((wall_yaw - curr_yaw + 180.0) % 360.0) - 180.0
                    yaw_cmd = int(max(-20, min(20, round(yaw_hold_err * YAW_HOLD_KP))))

                    # 2. 置中誤差低通濾波；丟線時平緩衰減回 0，避免舊誤差永遠把飛機推偏
                    if strip_err_x is not None:
                        err_x_filt = ERR_SMOOTH * err_x_filt + (1.0 - ERR_SMOOTH) * strip_err_x
                    else:
                        err_x_filt *= ERR_MISS_DECAY
                        if abs(err_x_filt) < 1.0:
                            err_x_filt = 0.0

                    if strip_err_y is not None:
                        err_y_filt = ERR_SMOOTH * err_y_filt + (1.0 - ERR_SMOOTH) * strip_err_y
                    else:
                        err_y_filt *= ERR_MISS_DECAY
                        if abs(err_y_filt) < 1.0:
                            err_y_filt = 0.0

                    # 3. 依位置調整巡航速度
                    front_band = {
                        "RIGHT": right_band,
                        "UP": top_band,
                        "LEFT": left_band,
                        "DOWN": bottom_band,
                    }[move_dir]

                    near_corner = can_turn and (front_band < BAND_EMPTY_THRESH * 2.0)
                    base = LINE_SPEED
                    if seg_elapsed < RECENTER_TIME and segment_idx > 0:
                        base = max(8, LINE_SPEED // 2)
                    elif near_corner:
                        base = CORNER_SPEED

                    turn_cond = False
                    active_err = 0.0
                    center_out = 0
                    active_strip_found = False
                    active_width_px = None

                    if move_dir == "RIGHT":
                        lr_speed = base
                        active_err = err_y_filt
                        active_strip_found = strip_err_y is not None
                        active_width_px = width_y
                        center_out = center_pid.update(active_err)
                        up_speed = center_out
                        turn_cond = (right_band < BAND_EMPTY_THRESH) and (
                            active[1] or active[0] or (strip_err_x is not None and abs(strip_err_x) < w_img * 0.30)
                        )

                    elif move_dir == "UP":
                        up_speed = base
                        active_err = err_x_filt
                        active_strip_found = strip_err_x is not None
                        active_width_px = width_x
                        center_out = center_pid.update(active_err)
                        lr_speed = center_out
                        turn_cond = (top_band < BAND_EMPTY_THRESH) and (
                            active[3] or active[6] or (strip_err_y is not None and abs(strip_err_y) < h_img * 0.30)
                        )

                    elif move_dir == "LEFT":
                        lr_speed = -base
                        active_err = err_y_filt
                        active_strip_found = strip_err_y is not None
                        active_width_px = width_y
                        center_out = center_pid.update(active_err)
                        up_speed = center_out
                        turn_cond = (left_band < BAND_EMPTY_THRESH) and (
                            active[7] or active[8] or (strip_err_x is not None and abs(strip_err_x) < w_img * 0.30)
                        )

                    elif move_dir == "DOWN":
                        up_speed = -base
                        active_err = err_x_filt
                        active_strip_found = strip_err_x is not None
                        active_width_px = width_x
                        center_out = center_pid.update(active_err)
                        lr_speed = center_out
                        turn_cond = (bottom_band < BAND_EMPTY_THRESH) and (
                            active[5] or active[2] or (strip_err_y is not None and abs(strip_err_y) < h_img * 0.30)
                        )

                    # 衝過頭全空補轉後的往回拉機制：直到重新抓到新線段或超時
                    if recovery_prev_dir is not None:
                        if active_strip_found or now >= recovery_until:
                            recovery_prev_dir = None
                        else:
                            if recovery_prev_dir == "RIGHT":
                                lr_speed -= RECOVERY_PULL_SPEED
                            elif recovery_prev_dir == "LEFT":
                                lr_speed += RECOVERY_PULL_SPEED
                            elif recovery_prev_dir == "UP":
                                up_speed -= RECOVERY_PULL_SPEED
                            elif recovery_prev_dir == "DOWN":
                                up_speed += RECOVERY_PULL_SPEED

                    # 選配：用線寬維持離牆距離（預設關閉，靠 Tello 內建光流維持 fwd=0）
                    if wall_hold_on == 1:
                        allow_wall = (not near_corner) and (not turn_cond) and (recovery_prev_dir is None)
                        fwd_speed = compute_wall_hold_fwd(active_width_px, allow_wall)
                    else:
                        fwd_speed = 0

                    # 正在確認轉角時先煞停，避免確認幀數期間衝過轉角
                    if can_turn and turn_cond:
                        lr_speed = 0
                        up_speed = 0
                        center_out = 0

                    # DOWN 段防觸地安全下限
                    if move_dir == "DOWN" and 0 < tof_cm < MIN_SAFE_TOF_CM:
                        up_speed = max(0, up_speed)

                    # 正常轉角偵測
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
                                switch_segment(next_idx, active_names, seg_elapsed, center_pid, reason="轉角偵測")
                        else:
                            if turn_counter > 0:
                                print(
                                    f"[TURN RESET] 轉角條件中斷 (can_turn={can_turn}, "
                                    f"turn_cond={turn_cond}, 亮格={active_names})"
                                )
                            turn_counter = 0

                        # 衝過頭全空自動補轉（附帶往回拉回線機制）
                        if can_turn and len(active_names) == 0 and not active_strip_found:
                            lost_line_counter += 1
                            if lost_line_counter >= LOST_CORNER_FRAMES:
                                switch_segment(
                                    next_idx, active_names, seg_elapsed, center_pid,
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
            # State 3: 看到終點 ArUco ID 2，對準並確認安全牆距後垂直降落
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
                        f"S3[Align Land] Z:{dist:.0f} X:{x_err:+.0f} Y:{y_err:+.0f} "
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
                        # 依最後一次看到終點 ArUco 的方向找回（避免衝過頭還越滑越遠）
                        if abs(last_s3_x_err) > 5.0:
                            lr_speed = 10 if last_s3_x_err > 0 else -10
                        if abs(last_s3_y_err) > 5.0:
                            up_speed = 10 if last_s3_y_err > 0 else -10
                        if s3_lost_frames >= 15:
                            fwd_speed = -6  # 微微後退擴大視野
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
                status_text = "S4: Landed. Rect Track Complete!"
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
                f"[{mode_tag}] State:{current_state} | Seg:{seg_label} | Active:{','.join(active_names)}",
                (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 200, 0), 2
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

            cv2.imshow("Lab10 Rect Line Follower (Fixed)", display_frame)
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
