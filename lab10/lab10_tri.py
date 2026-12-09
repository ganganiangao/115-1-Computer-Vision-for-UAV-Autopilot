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
# 斜線賽道參數微調區 (ArUco ID 4)
# ==========================================
ARUCO_ID = 4                 # 斜線賽道 ArUco ID
MARKER_LENGTH = 15.0         # ArUco 實際邊長 (cm)
WALL_TARGET_DIST = 95.0      # 起飛/降落對準牆上 ArUco 的目標距離 (cm)

BLACK_THRESH = 63            # 現場實測二值化門檻
MORPH_KERNEL = 7             # 現場實測侵蝕/膨脹核大小

DIAG_LR_SPEED = 20           # 斜線段 (UP_RIGHT) 穩定向右速度，確保飛滿底邊寬度
DIAG_UP_SPEED = 13           # 斜線段 (UP_RIGHT) 基準上升速度 (對應約 30~35° 斜線)
DOWN_SPEED = 19              # 右側垂直線下降速度
LEFT_SPEED = 17              # 底部水平線向左回程速度

CENTER_KP = 0.12             # 帶狀置中比例增益 (v2: 0.075 太弱，偏 100px 只給 7)
CENTER_KD = 0.015            # 帶狀置中微分阻尼 (v2: 0.040 -> 0.015，避免雜訊被 D 項放大)
CENTER_DEADBAND = 16.0       # 誤差在 ±16 px 內不修正
CENTER_MAX = 15              # 置中修正最大調整量 (v2: 12 -> 15)

# v2: 投影找線參數
LINE_RUN_FILL = 0.6          # 直線/橫線：某欄(列)在帶子裡至少 60% 是白的，才算線真的穿過
DIAG_STRIP_W = 0.05          # 斜線：在畫面正中央取一條很窄的直條 (畫面寬的 5%) 來量斜線高度
DIAG_RUN_FILL = 0.4          # 斜線：窄直條裡某一列至少 40% 是白的才算 (斜線每列只蓋住一部分)
DIAG_MAX_RUN = 0.35          # 斜線：一段連續的列超過畫面高 35% 就不是斜線 (是直的線)，排除
ERR_SMOOTH = 0.5             # 置中誤差低通濾波 (0=不濾波，越大越平滑但反應越慢)
CORNER_SLOW = 0.6            # 接近轉角時，前進速度乘上這個比例
RECENTER_TIME = 0.6          # 剛轉完的前幾秒先用半速，讓置中先把線拉回中間

YAW_HOLD_KP = 1.5            # State 2 維持機身平行牆面的航向鎖定增益
CELL_FILL_THRESH = 0.08      # 九宮格單格黑線像素佔比門檻
BAND_EMPTY_THRESH = 0.025    # 整排邊帶低於此值才算「前方線條結束」

MIN_LEAVE_TIME = 12.0        # 離開起點後，至少飛幾秒才允許再次偵測終點降落
MIN_SEGMENT_TIME = 2.5       # 每次轉向後，至少飛幾秒才允許偵測下一個轉角
TURN_CONFIRM_FRAMES = 3      # 轉角條件需連續成立幾幀才真正轉向
LOST_CORNER_FRAMES = 4       # 可轉角後若畫面連續全空幾幀，自動判定已衝過頭並補轉

DEBUG_LOG_INTERVAL = 0.35    # 終端機定期印出遙測數據的間隔 (秒)

# ==========================================
# 全域狀態變數
# ==========================================
is_flying = False
is_busy_cmd = False
dry_run = False              # 按 [t] 切換地面模擬模式
current_state = 0
move_dir = "UP_RIGHT"        # 斜線賽道順序: UP_RIGHT -> DOWN -> LEFT
track_start_time = 0.0
segment_start_time = 0.0
diag_segment_duration = 5.0  # 記錄 UP_RIGHT 段實際耗時，作為 DOWN 段最低時間參考
turn_counter = 0
lost_line_counter = 0
wall_yaw = 0
last_diag_y = None           # v2: 上一幀斜線在畫面中央的 y
last_vline_x = None          # v2: 上一幀直線 (右側往下那段) 的 x
last_hline_y = None          # v2: 上一幀橫線 (底部往左那段) 的 y
err_diag_f = 0.0             # v2: 濾波後的誤差
err_x_f = 0.0
err_y_f = 0.0

CELL_NAMES = ["TL", "TC", "TR", "ML", "MC", "MR", "BL", "BC", "BR"]


class SimplePID:
    def __init__(self, kp, ki, kd, min_output=10, max_output=25, deadband=3.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.min_output = min_output
        self.max_output = max_output
        self.deadband = deadband
        self.prev_error = 0.0
        self.integral = 0.0
        self.prev_time = time.time()

    def reset(self):
        self.prev_error = 0.0
        self.integral = 0.0
        self.prev_time = time.time()

    def update(self, error, custom_max=None):
        current_time = time.time()
        dt = max(0.001, current_time - self.prev_time)

        if abs(error) <= self.deadband:
            self.prev_error = error
            self.prev_time = current_time
            return 0

        self.integral = max(-50.0, min(50.0, self.integral + error * dt))
        derivative = (error - self.prev_error) / dt
        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)

        self.prev_error = error
        self.prev_time = current_time

        if self.min_output > 0:
            if 0 < output < self.min_output:
                output = self.min_output
            elif -self.min_output < output < 0:
                output = -self.min_output

        max_lim = custom_max if custom_max is not None else self.max_output
        return int(max(-max_lim, min(max_lim, output)))


def async_takeoff(drone):
    global is_flying, is_busy_cmd, current_state, move_dir, turn_counter, lost_line_counter
    if is_busy_cmd or is_flying:
        print(f"[WARN] 忽略起飛指令 (is_busy_cmd={is_busy_cmd}, is_flying={is_flying})")
        return
    is_busy_cmd = True
    try:
        current_state = 0
        move_dir = "UP_RIGHT"
        turn_counter = 0
        lost_line_counter = 0
        print("[CMD] 發送 takeoff 指令中...")
        drone.takeoff()
        is_flying = True
        print(f"[INFO] Takeoff complete | Height={safe_get(drone.get_height)}cm | Yaw={safe_get(drone.get_yaw)}°")
    except Exception as e:
        print(f"[Takeoff Error] {e}")
    finally:
        is_busy_cmd = False


def async_land(drone):
    global is_flying, is_busy_cmd
    if is_busy_cmd:
        print("[WARN] 忽略重複降落指令 (is_busy_cmd=True)")
        return
    is_busy_cmd = True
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


def safe_get(func, default=0):
    try:
        return func()
    except Exception:
        return default


def reset_line_tracking():
    global last_diag_y, last_vline_x, last_hline_y, err_diag_f, err_x_f, err_y_f
    last_diag_y = None
    last_vline_x = None
    last_hline_y = None
    err_diag_f = 0.0
    err_x_f = 0.0
    err_y_f = 0.0


def switch_direction(new_dir, active_names, seg_elapsed, center_pid, reason="轉角偵測"):
    global move_dir, segment_start_time, turn_counter, lost_line_counter, diag_segment_duration
    center_pid.reset()
    reset_line_tracking()
    if move_dir == "UP_RIGHT" and new_dir == "DOWN" and seg_elapsed >= 3.0:
        diag_segment_duration = seg_elapsed
        print(f"\n[TURN >>>] ({reason}) {move_dir} -> {new_dir} | 本段耗時:{seg_elapsed:.2f}s (更新斜線基準時間) | 亮格:{active_names}\n")
    else:
        print(f"\n[TURN >>>] ({reason}) {move_dir} -> {new_dir} | 本段耗時:{seg_elapsed:.2f}s | 亮格:{active_names}\n")
    move_dir = new_dir
    segment_start_time = time.time()
    turn_counter = 0
    lost_line_counter = 0


def keyboard(drone, key):
    global is_flying, dry_run, current_state, move_dir, track_start_time, segment_start_time, turn_counter, lost_line_counter, wall_yaw
    fb_speed = 45
    lf_speed = 45
    ud_speed = 50
    degree = 45

    if key == ord("1"):
        threading.Thread(target=async_takeoff, args=(drone,), daemon=True).start()
    elif key == ord("2"):
        threading.Thread(target=async_land, args=(drone,), daemon=True).start()
    elif key == ord("3"):
        drone.send_rc_control(0, 0, 0, 0)
        print("[MANUAL] Emergency Hover Stop (RC=0,0,0,0)!")
    elif key == ord("t"):
        dry_run = not dry_run
        current_state = 0
        move_dir = "UP_RIGHT"
        turn_counter = 0
        lost_line_counter = 0
        print(f"\n[TEST] 地面模擬模式 (Dry-Run): {'開啟' if dry_run else '關閉'}\n")
    elif key == ord("r"):
        current_state = 0
        move_dir = "UP_RIGHT"
        turn_counter = 0
        lost_line_counter = 0
        print("[INFO] State reset to 0, Dir reset to UP_RIGHT")
    elif key == ord("n"):
        current_state += 1
        if current_state == 2:
            now = time.time()
            track_start_time = now
            segment_start_time = now
            move_dir = "UP_RIGHT"
            turn_counter = 0
            lost_line_counter = 0
            wall_yaw = safe_get(drone.get_yaw, 0)
            reset_line_tracking()
        print(f"[MANUAL] Forced jump to STATE {current_state} (wall_yaw={wall_yaw}°)")
    elif key == ord("b"):
        current_state = max(0, current_state - 1)
        print(f"[MANUAL] Forced back to STATE {current_state}")
    elif key == ord("w"):
        drone.send_rc_control(0, fb_speed, 0, 0)
    elif key == ord("s"):
        drone.send_rc_control(0, -fb_speed, 0, 0)
    elif key == ord("a"):
        drone.send_rc_control(-lf_speed, 0, 0, 0)
    elif key == ord("d"):
        drone.send_rc_control(lf_speed, 0, 0, 0)
    elif key == ord("x"):
        drone.send_rc_control(0, 0, ud_speed, 0)
    elif key == ord("z"):
        drone.send_rc_control(0, 0, -ud_speed, 0)
    elif key == ord("c"):
        drone.send_rc_control(0, 0, 0, degree)
    elif key == ord("v"):
        drone.send_rc_control(0, 0, 0, -degree)
    elif key == ord("5"):
        print(f"[QUERY] Height:{safe_get(drone.get_height)}cm | ToF:{safe_get(drone.get_distance_tof)}cm | Yaw:{safe_get(drone.get_yaw)}°")
    elif key == ord("6"):
        print(f"[QUERY] Battery:{safe_get(drone.get_battery)}% | Temp:{safe_get(drone.get_temperature)}°C")


def get_marker_pose(corners, ids, target_id, marker_length, intrinsic, distortion):
    if ids is None or len(corners) == 0:
        return False, None, None, 0.0, 0.0, 0.0, 0.0
    flat_ids = ids.flatten()
    if target_id not in flat_ids:
        return False, None, None, 0.0, 0.0, 0.0, 0.0

    idx = list(flat_ids).index(target_id)
    rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
        corners, marker_length, intrinsic, distortion
    )
    rvec, tvec = rvecs[idx][0], tvecs[idx][0]
    x_err, y_err, dist = tvec[0], -tvec[1], tvec[2]

    R, _ = cv2.Rodrigues(rvec)
    Z_prime = np.dot(R, np.array([0, 0, 1]))
    yaw_deg = math.degrees(math.atan2(Z_prime[0], Z_prime[2]))
    return True, rvec, tvec, x_err, y_err, dist, yaw_deg


def preprocess_wall_line(bgr_frame, corners, thresh_val, morph_size):
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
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
                -1
            )

    k = max(3, morph_size | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def find_line_in_band(band, axis, prev_pos, fill_ratio=LINE_RUN_FILL, max_run=None, prefer="center"):
    """v2: 用投影找線，取代重心 (moments)。
    axis=0: 對每一欄數白點 -> 找「直的線」的 x
    axis=1: 對每一列數白點 -> 找「橫的線」的 y
    只有幾乎整條穿過帶子的欄/列才算數，所以轉角的另一段、木紋、雜點都不會把位置拉走。
    有好幾段候選時，挑最靠近上一幀位置的那段。找不到回傳 None。
    max_run: 一段連續的欄/列超過這個長度就丟掉 (斜線用來排除直的線)
    prefer: 沒有上一幀位置時怎麼挑。"center"=最靠近帶子中間，"first"=最上面/最左邊那段
    """
    length = band.shape[axis]
    proj = np.count_nonzero(band, axis=axis)
    idx = np.flatnonzero(proj >= fill_ratio * length)
    if idx.size == 0:
        return None
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    if max_run is not None:
        runs = [r for r in runs if len(r) <= max_run]
        if not runs:
            return None
    centers = [float(r.mean()) for r in runs]
    if prev_pos is not None:
        return min(centers, key=lambda c: abs(c - prev_pos))
    if prefer == "first":
        return min(centers)
    return min(centers, key=lambda c: abs(c - len(proj) / 2.0))


def analyze_nine_grid_and_strips(mask, display_frame):
    """
    九宮格索引:
      0(TL)  1(TC)  2(TR)
      3(ML)  4(MC)  5(MR)
      6(BL)  7(BC)  8(BR)
    """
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
            cv2.putText(display_frame, f"{CELL_NAMES[idx]}:{fill_ratio:.2f}",
                        (x1 + 4, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    top_band = (ratios[0] + ratios[1] + ratios[2]) / 3.0
    bottom_band = (ratios[6] + ratios[7] + ratios[8]) / 3.0
    left_band = (ratios[0] + ratios[3] + ratios[6]) / 3.0
    right_band = (ratios[2] + ratios[5] + ratios[8]) / 3.0
    bands = (top_band, bottom_band, left_band, right_band)

    global last_diag_y, last_vline_x, last_hline_y

    # 1. 斜線 (UP_RIGHT)：畫面正中央一條很窄的直條，一列一列數，找斜線經過中央時的 y
    #    斜線在窄條裡每一列只蓋住一部分，所以門檻用 DIAG_RUN_FILL；
    #    太長的一段 (直的線) 用 DIAG_MAX_RUN 排除；
    #    第一次找時選最上面那段 (起點附近底線也會經過中央，斜線一定在它上面)
    sw = max(8, int(w * DIAG_STRIP_W))
    d_x1 = w // 2 - sw // 2
    d_x2 = d_x1 + sw
    cv2.rectangle(display_frame, (d_x1, 0), (d_x2, h - 1), (0, 255, 255), 1)
    diag_err_y = None
    dy = find_line_in_band(mask[:, d_x1:d_x2], axis=1, prev_pos=last_diag_y,
                           fill_ratio=DIAG_RUN_FILL, max_run=int(h * DIAG_MAX_RUN), prefer="first")
    if dy is not None:
        last_diag_y = dy
        diag_err_y = (h / 2.0) - dy      # 正值 = 線在中央上方 (飛太低) -> 加速爬升
        cv2.circle(display_frame, (w // 2, int(dy)), 6, (0, 255, 255), -1)   # 黃點

    # 2. 直線 (DOWN 以及判斷右上頂點)：中間 1/3 橫條，一欄一欄數，找「整條直穿過」的欄
    #    斜線、底線在每一欄只佔很少格，不會被當成直線，所以不用再切掉左邊 25%
    h_band_y1 = int(h * 0.33)
    h_band_y2 = int(h * 0.67)
    strip_err_x = None
    vx_ = find_line_in_band(mask[h_band_y1:h_band_y2, :], axis=0, prev_pos=last_vline_x)
    if vx_ is not None:
        last_vline_x = vx_
        strip_err_x = vx_ - (w / 2.0)
        cv2.circle(display_frame, (int(vx_), (h_band_y1 + h_band_y2) // 2), 6, (255, 180, 0), -1)  # 藍點

    # 3. 橫線 (LEFT 以及判斷右下轉角)：中間 1/3 直條，一列一列數，找「整條橫穿過」的列
    #    往左飛時上方的斜線也會進到這個直條，但每一列只佔一小段，不會把位置往上拉
    v_band_x1 = int(w * 0.33)
    v_band_x2 = int(w * 0.67)
    strip_err_y = None
    hy = find_line_in_band(mask[:, v_band_x1:v_band_x2], axis=1, prev_pos=last_hline_y)
    if hy is not None:
        last_hline_y = hy
        strip_err_y = (h / 2.0) - hy
        cv2.circle(display_frame, ((v_band_x1 + v_band_x2) // 2, int(hy)), 6, (255, 0, 255), -1)  # 粉紅點

    cv2.drawMarker(display_frame, (w // 2, h // 2), (0, 255, 0), cv2.MARKER_CROSS, 18, 1)

    return active, active_names, ratios, bands, diag_err_y, strip_err_x, strip_err_y


def main():
    global current_state, move_dir, track_start_time, segment_start_time, turn_counter, lost_line_counter, wall_yaw
    global err_diag_f, err_x_f, err_y_f

    fs = cv2.FileStorage("calibration_result.xml", cv2.FILE_STORAGE_READ)
    intrinsic = fs.getNode("intrinsic").mat()
    distortion = fs.getNode("distortion").mat()
    fs.release()

    if intrinsic is None or distortion is None:
        print("[ERROR] 無法讀取 calibration_result.xml！")
        return

    x_pid = SimplePID(kp=0.55, ki=0.0, kd=0.05, min_output=10, max_output=25)
    y_pid = SimplePID(kp=0.75, ki=0.0, kd=0.05, min_output=12, max_output=25)
    z_pid = SimplePID(kp=0.85, ki=0.0, kd=0.05, min_output=12, max_output=25)
    yaw_pid = SimplePID(kp=2.0, ki=0.0, kd=0.05, min_output=10, max_output=25)

    center_pid = SimplePID(
        kp=CENTER_KP,
        ki=0.0,
        kd=CENTER_KD,
        min_output=0,
        max_output=CENTER_MAX,
        deadband=CENTER_DEADBAND
    )

    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    parameters = aruco.DetectorParameters_create()

    cv2.namedWindow("Tuning")
    cv2.createTrackbar("BlackThresh", "Tuning", BLACK_THRESH, 150, lambda x: None)
    cv2.createTrackbar("MorphKernel", "Tuning", MORPH_KERNEL, 21, lambda x: None)
    cv2.createTrackbar("DiagUpSpd", "Tuning", DIAG_UP_SPEED, 25, lambda x: None)

    drone = Tello()
    drone.connect()
    print("=" * 65)
    print(f"[SYSTEM] Tello Connected | Battery: {safe_get(drone.get_battery)}% | Temp: {safe_get(drone.get_temperature)}°C")
    print("快捷鍵: [1]起飛 [2]降落 [3]急停 [t]地面模擬 [r]重置 [n]跳下一狀態 [5]查高度 [ESC]緊降")
    print("=" * 65)
    drone.streamon()
    time.sleep(2)
    frame_read = drone.get_frame_read()

    target_reached_counter = 0
    last_debug_print = 0.0
    prev_turn_counter = 0

    try:
        while True:
            now = time.time()
            frame = frame_read.frame
            if frame is None:
                cv2.waitKey(1)
                continue

            display_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)

            corners, ids, _ = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)
            if ids is not None:
                aruco.drawDetectedMarkers(display_frame, corners, ids)

            thresh_val = cv2.getTrackbarPos("BlackThresh", "Tuning")
            morph_size = cv2.getTrackbarPos("MorphKernel", "Tuning")
            diag_up_base = max(8, cv2.getTrackbarPos("DiagUpSpd", "Tuning"))

            line_mask = preprocess_wall_line(display_frame, corners, thresh_val, morph_size)
            active, active_names, ratios, bands, diag_err_y, strip_err_x, strip_err_y = analyze_nine_grid_and_strips(
                line_mask, display_frame
            )
            top_band, bottom_band, left_band, right_band = bands

            curr_yaw = safe_get(drone.get_yaw, 0)
            vx = safe_get(drone.get_speed_x, 0)
            height_cm = safe_get(drone.get_height, 0)

            lr_speed, fwd_speed, up_speed, yaw_speed = 0, 0, 0, 0
            status_text = "Waiting..."
            debug_detail = ""

            # ==========================================================
            # State 0 & 1: 尋找並精準將 ID 4 置中於畫面中央
            # ==========================================================
            if current_state in [0, 1]:
                found, rvec, tvec, x_err, y_err, dist, yaw_deg = get_marker_pose(
                    corners, ids, ARUCO_ID, MARKER_LENGTH, intrinsic, distortion
                )
                if found:
                    if current_state == 0:
                        print(f"\n[STATE 0 -> 1] 偵測到 ArUco ID {ARUCO_ID} | 初始距離:{dist:.1f}cm | X:{x_err:.1f} | Y:{y_err:.1f}")
                    current_state = 1
                    aruco.drawAxis(display_frame, intrinsic, distortion, rvec, tvec, 10)
                    z_err = dist - WALL_TARGET_DIST
                    yaw_diff = (yaw_deg - 180 + 180) % 360 - 180

                    lr_speed = x_pid.update(x_err)
                    up_speed = y_pid.update(y_err)
                    fwd_speed = z_pid.update(z_err)
                    yaw_speed = -yaw_pid.update(yaw_diff)

                    ok_z = abs(z_err) <= 10.0
                    ok_x = abs(x_err) <= 7.0
                    ok_y = abs(y_err) <= 7.0
                    ok_yaw = abs(yaw_diff) <= 8.0
                    is_aligned = ok_z and ok_x and ok_y and ok_yaw

                    target_reached_counter = target_reached_counter + 1 if is_aligned else max(0, target_reached_counter - 1)
                    status_text = f"S1[Center ID:{ARUCO_ID}] Z:{dist:.0f} X:{x_err:+.1f} Y:{y_err:+.1f} ({target_reached_counter}/12)"
                    debug_detail = (
                        f"ID4 Found | Dist:{dist:.1f}(err:{z_err:+.1f},{'OK' if ok_z else 'NG'}) "
                        f"X:{x_err:+.1f}({'OK' if ok_x else 'NG'}) Y:{y_err:+.1f}({'OK' if ok_y else 'NG'}) "
                        f"YawDiff:{yaw_diff:+.1f}({'OK' if ok_yaw else 'NG'}) Cnt:{target_reached_counter}/12"
                    )

                    if (is_flying or dry_run) and target_reached_counter >= 12:
                        target_reached_counter = 0
                        turn_counter = 0
                        lost_line_counter = 0
                        x_pid.reset(); y_pid.reset(); z_pid.reset(); yaw_pid.reset(); center_pid.reset()
                        move_dir = "UP_RIGHT"
                        wall_yaw = curr_yaw
                        track_start_time = now
                        segment_start_time = now
                        current_state = 2
                        reset_line_tracking()
                        print(f"\n[STATE 1 -> 2] ID {ARUCO_ID} 已精準置中！鎖定 wall_yaw={wall_yaw}°, 開始沿斜線 UP_RIGHT 爬升\n")
                else:
                    detected_list = ids.flatten().tolist() if ids is not None else []
                    status_text = f"S{current_state}: Searching ArUco ID {ARUCO_ID}..."
                    debug_detail = f"Searching ID {ARUCO_ID} (目前畫面看到 IDs: {detected_list})"

            # ==========================================================
            # State 2: 三角形追線 (UP_RIGHT -> DOWN -> LEFT)
            # ==========================================================
            elif current_state == 2:
                elapsed = now - track_start_time
                seg_elapsed = now - segment_start_time

                min_seg_req = max(MIN_SEGMENT_TIME, diag_segment_duration * 0.50) if move_dir == "DOWN" else MIN_SEGMENT_TIME
                can_turn = seg_elapsed >= min_seg_req

                found_end, _, _, _, _, _, _ = get_marker_pose(
                    corners, ids, ARUCO_ID, MARKER_LENGTH, intrinsic, distortion
                )
                if found_end:
                    if move_dir == "LEFT" and elapsed > MIN_LEAVE_TIME:
                        print(f"\n[STATE 2 -> 3] 已轉入 LEFT 並偵測到終點 ArUco ID {ARUCO_ID} (總飛行:{elapsed:.1f}s) -> 進入降落對齊\n")
                        target_reached_counter = 0
                        current_state = 3
                        continue
                    else:
                        if now - last_debug_print >= DEBUG_LOG_INTERVAL:
                            print(f"[INFO] 看到 ID {ARUCO_ID} 但尚未轉入最後一段 LEFT (Dir={move_dir}, T={elapsed:.1f}s)，忽略繼續追線")

                # 1. IMU 航向角鎖定
                yaw_hold_err = (wall_yaw - curr_yaw + 180) % 360 - 180
                yaw_speed = -int(max(-20, min(20, yaw_hold_err * YAW_HOLD_KP)))

                # 2. 前後速度阻尼
                if abs(vx) >= 1:
                    fwd_speed = int(max(-10, min(10, -vx * 5)))

                turn_cond = False
                active_err = 0.0
                center_out = 0

                # v2: 誤差低通濾波；這一幀找不到線就沿用上一次的值，不會突然歸零
                if diag_err_y is not None:
                    err_diag_f = ERR_SMOOTH * err_diag_f + (1 - ERR_SMOOTH) * diag_err_y
                if strip_err_x is not None:
                    err_x_f = ERR_SMOOTH * err_x_f + (1 - ERR_SMOOTH) * strip_err_x
                if strip_err_y is not None:
                    err_y_f = ERR_SMOOTH * err_y_f + (1 - ERR_SMOOTH) * strip_err_y

                # v2: 前進速度倍率：剛轉完半速；快到轉角時減速
                if move_dir == "UP_RIGHT":
                    near_corner = (strip_err_x is not None) or (right_band < BAND_EMPTY_THRESH * 2)
                elif move_dir == "DOWN":
                    near_corner = bottom_band < BAND_EMPTY_THRESH * 2
                else:
                    near_corner = False
                if seg_elapsed < RECENTER_TIME:
                    spd = 0.5
                elif can_turn and near_corner:
                    spd = CORNER_SLOW
                else:
                    spd = 1.0

                if move_dir == "UP_RIGHT":
                    # 向右速度固定，只用「斜線經過畫面中央的高度」微調上升速度
                    active_err = err_diag_f
                    center_out = center_pid.update(active_err)
                    lr_speed = int(DIAG_LR_SPEED * spd)
                    up_speed = int(max(6, min(25, diag_up_base + center_out)) * spd)

                    # v2 頂點判斷：中間橫條出現「整條直穿過」的直線 (往下那段)，而且右邊整排沒線
                    #   -> 線在這裡轉往下了。不必等上排清空，也不必等衝過頭線跑到左邊才轉
                    vertex_v2 = (strip_err_x is not None) and (right_band < BAND_EMPTY_THRESH)
                    vertex_reached = (top_band < BAND_EMPTY_THRESH) and (active[7] or active[8] or active[6])
                    slight_overshoot = (right_band < 0.015) and (top_band < 0.03) and (active[3] or active[6])
                    turn_cond = vertex_v2 or vertex_reached or slight_overshoot
                    next_dir = "DOWN"

                elif move_dir == "DOWN":
                    up_speed = -int(DOWN_SPEED * spd)
                    active_err = err_x_f
                    center_out = center_pid.update(active_err)
                    # v2: 投影不會把斜線當成直線，左右修正不用再限制成 -6 ~ 14
                    lr_speed = center_out
                    # 右下轉角：下面整排沒線，且出現往左的橫線 (投影找到橫線，或 ML/MC/TL 亮)
                    turn_cond = (bottom_band < BAND_EMPTY_THRESH) and (
                        (strip_err_y is not None) or active[3] or active[4] or active[0])
                    next_dir = "LEFT"

                elif move_dir == "LEFT":
                    lr_speed = -int(LEFT_SPEED * spd)
                    active_err = err_y_f
                    center_out = center_pid.update(active_err)
                    up_speed = center_out
                    turn_cond = False
                    next_dir = "LEFT"

                # v2: 正在確認轉角時先停止側向修正，避免被轉角拉偏
                if can_turn and turn_cond:
                    if move_dir == "UP_RIGHT":
                        up_speed = int(diag_up_base * spd)
                    elif move_dir == "DOWN":
                        lr_speed = 0
                    center_out = 0

                if move_dir != "LEFT":
                    if can_turn and turn_cond:
                        turn_counter += 1
                        if turn_counter != prev_turn_counter:
                            print(f"[TURN CHECK] 偵測到轉角 ({move_dir}->{next_dir}) 累積幀數: {turn_counter}/{TURN_CONFIRM_FRAMES} | 亮格:{active_names} | Bands(T:{top_band:.3f},B:{bottom_band:.3f},L:{left_band:.3f},R:{right_band:.3f})")
                        if turn_counter >= TURN_CONFIRM_FRAMES:
                            switch_direction(next_dir, active_names, seg_elapsed, center_pid, reason="轉角偵測")
                    else:
                        if prev_turn_counter > 0 and turn_counter == 0:
                            print(f"[TURN RESET] 轉角條件中斷 (can_turn={can_turn}, turn_cond={turn_cond}, 亮格={active_names})")
                        turn_counter = 0
                    prev_turn_counter = turn_counter

                    if can_turn and len(active_names) == 0:
                        lost_line_counter += 1
                        if lost_line_counter >= LOST_CORNER_FRAMES:
                            switch_direction(next_dir, active_names, seg_elapsed, center_pid, reason="飛過轉角全空補轉")
                    else:
                        lost_line_counter = 0

                status_text = f"S2[{move_dir}] SegT:{seg_elapsed:.1f}/{min_seg_req:.1f}s | Err:{active_err:+.0f}->{center_out:+d} | Turn:{turn_counter}/{TURN_CONFIRM_FRAMES}"
                debug_detail = (
                    f"Dir:{move_dir} SegT:{seg_elapsed:.1f}/{min_seg_req:.1f}s({'可轉' if can_turn else '鎖定'}) | "
                    f"Grid:{active_names} Bands(T:{top_band:.2f},B:{bottom_band:.2f},L:{left_band:.2f},R:{right_band:.2f}) | "
                    f"Err:{active_err:+.0f}->Out:{center_out:+d} | YawErr:{yaw_hold_err:+d}° H:{height_cm}cm"
                )

            # ==========================================================
            # State 3: 看到終點 ArUco ID 4，精準對準中心後垂直降落
            # ==========================================================
            elif current_state == 3:
                found, rvec, tvec, x_err, y_err, dist, yaw_deg = get_marker_pose(
                    corners, ids, ARUCO_ID, MARKER_LENGTH, intrinsic, distortion
                )
                if found:
                    aruco.drawAxis(display_frame, intrinsic, distortion, rvec, tvec, 10)
                    z_err = dist - WALL_TARGET_DIST
                    yaw_diff = (yaw_deg - 180 + 180) % 360 - 180
                    lr_speed = x_pid.update(x_err)
                    up_speed = y_pid.update(y_err)
                    fwd_speed = z_pid.update(z_err)
                    yaw_speed = -yaw_pid.update(yaw_diff)

                    is_centered = (abs(x_err) <= 8.0) and (abs(y_err) <= 8.0) and (abs(z_err) <= 12.0)
                    target_reached_counter = target_reached_counter + 1 if is_centered else max(0, target_reached_counter - 1)
                    status_text = f"S3[Align Land ID:{ARUCO_ID}] X:{x_err:+.1f} Y:{y_err:+.1f} ({target_reached_counter}/10)"
                    debug_detail = f"End ID4 | Dist:{dist:.1f} X:{x_err:+.1f} Y:{y_err:+.1f} LandCnt:{target_reached_counter}/10"

                    if (is_flying or dry_run) and target_reached_counter >= 10:
                        current_state = 4
                        if dry_run:
                            print(f"\n[DRY-RUN] 到達終點 ID {ARUCO_ID}，模擬降落完成！\n")
                        else:
                            print(f"\n[STATE 3 -> 4] 到達終點 ID {ARUCO_ID}，執行降落！\n")
                            threading.Thread(target=async_land, args=(drone,), daemon=True).start()
                else:
                    if move_dir == "LEFT":
                        lr_speed = -12
                    elif move_dir == "DOWN":
                        up_speed = -12
                    status_text = f"S3: Searching End ID {ARUCO_ID}..."
                    debug_detail = f"S3 Lost ID {ARUCO_ID}, sliding {move_dir} to re-acquire"

            elif current_state == 4:
                status_text = "S4: Landed. Triangle Track Complete!"
                debug_detail = "Mission Finished (State 4)"

            if now - last_debug_print >= DEBUG_LOG_INTERVAL:
                last_debug_print = now
                mode_str = "DRY" if dry_run else ("FLY" if is_flying else "IDL")
                print(f"[{mode_str}|S{current_state}] {debug_detail} => RC(LR:{lr_speed:+d}, FB:{fwd_speed:+d}, UD:{up_speed:+d}, YAW:{-yaw_speed:+d})")

            mode_tag = "DRY-RUN" if dry_run else ("FLYING" if is_flying else "IDLE")
            cv2.putText(display_frame, f"[{mode_tag}] State: {current_state} | Tri(ID {ARUCO_ID}) | Dir: {move_dir} | Active: {','.join(active_names)}",
                        (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2)
            cv2.putText(display_frame, status_text,
                        (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
            cv2.putText(display_frame, f"RC:[LR:{lr_speed}, FB:{fwd_speed}, UD:{up_speed}, YAW:{-yaw_speed}] H:{height_cm}cm Yaw:{curr_yaw}",
                        (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)

            cv2.imshow("Lab10 Triangle Line Follower", display_frame)
            cv2.imshow("Binary Mask (No Wood Grain)", line_mask)

            key = cv2.waitKey(1) & 0xFF
            if key != 255 and key != -1:
                if key == 27:
                    threading.Thread(target=async_land, args=(drone,), daemon=True).start()
                    time.sleep(1)
                    break
                keyboard(drone, key)
            else:
                if is_flying and not dry_run and not is_busy_cmd and current_state < 4:
                    drone.send_rc_control(lr_speed, fwd_speed, up_speed, -yaw_speed)

    except KeyboardInterrupt:
        drone.land()
    finally:
        drone.send_rc_control(0, 0, 0, 0)
        drone.streamoff()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()