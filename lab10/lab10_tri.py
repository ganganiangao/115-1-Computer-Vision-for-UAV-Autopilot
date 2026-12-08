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

CENTER_KP = 0.075            # 帶狀置中比例增益
CENTER_KD = 0.040            # 帶狀置中微分阻尼
CENTER_DEADBAND = 16.0       # 誤差在 ±16 px 內不修正
CENTER_MAX = 12              # 置中修正最大調整量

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


def switch_direction(new_dir, active_names, seg_elapsed, center_pid, reason="轉角偵測"):
    global move_dir, segment_start_time, turn_counter, lost_line_counter, diag_segment_duration
    center_pid.reset()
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

    # 1. 右上象限方框 (x = 45% ~ 85%, y = 10% ~ 55%)：專用於斜線 UP_RIGHT 高度追蹤
    u_x1, u_x2 = int(w * 0.45), int(w * 0.85)
    u_y1, u_y2 = int(h * 0.10), int(h * 0.55)
    cv2.rectangle(display_frame, (u_x1, u_y1), (u_x2, u_y2), (255, 255, 0), 1)
    diag_box = mask[u_y1:u_y2, u_x1:u_x2]
    M_u = cv2.moments(diag_box)
    target_diag_y = (u_y1 + u_y2) / 2.0
    diag_err_y = 0.0
    if M_u["m00"] > 0:
        cx_u = int(M_u["m10"] / M_u["m00"]) + u_x1
        cy_u = int(M_u["m01"] / M_u["m00"]) + u_y1
        cv2.circle(display_frame, (cx_u, cy_u), 6, (0, 255, 255), -1)  # 黃點：斜線追蹤質心
        diag_err_y = target_diag_y - cy_u  # 正值=線在目標上方(飛太低)->需加速爬升；負值=飛太高->減緩爬升

    # 2. 中央橫條 (y = 33% ~ 67%, 忽略最左側 25%)：專用於垂直右側邊 DOWN 水平置中
    h_band_y1 = int(h * 0.33)
    h_band_y2 = int(h * 0.67)
    left_cut = int(w * 0.25)
    horiz_strip = mask[h_band_y1:h_band_y2, left_cut:]
    M_h = cv2.moments(horiz_strip)
    strip_err_x = 0.0
    if M_h["m00"] > 0:
        cx = int(M_h["m10"] / M_h["m00"]) + left_cut
        cy = int(M_h["m01"] / M_h["m00"]) + h_band_y1
        cv2.circle(display_frame, (cx, cy), 6, (255, 180, 0), -1)
        strip_err_x = cx - (w / 2.0)

    # 3. 中央直條 (x = 33% ~ 67%)：專用於水平底線 LEFT 垂直置中
    v_band_x1 = int(w * 0.33)
    v_band_x2 = int(w * 0.67)
    vert_strip = mask[:, v_band_x1:v_band_x2]
    M_v = cv2.moments(vert_strip)
    strip_err_y = 0.0
    if M_v["m00"] > 0:
        cx = int(M_v["m10"] / M_v["m00"]) + v_band_x1
        cy = int(M_v["m01"] / M_v["m00"])
        cv2.circle(display_frame, (cx, cy), 6, (255, 0, 255), -1)
        strip_err_y = (h / 2.0) - cy

    cv2.drawMarker(display_frame, (w // 2, h // 2), (0, 255, 0), cv2.MARKER_CROSS, 18, 1)

    return active, active_names, ratios, bands, diag_err_y, strip_err_x, strip_err_y


def main():
    global current_state, move_dir, track_start_time, segment_start_time, turn_counter, lost_line_counter, wall_yaw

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

                if move_dir == "UP_RIGHT":
                    # 保持穩定向右速度 (DIAG_LR_SPEED=20) 確保完整飛到最右側頂點，
                    # 僅根據右上象限方框內的斜線垂直高度誤差 (diag_err_y) 微調上升速度
                    active_err = diag_err_y
                    center_out = center_pid.update(active_err)
                    lr_speed = DIAG_LR_SPEED
                    up_speed = int(max(8, min(20, diag_up_base + center_out)))

                    # 到達右上頂點：頂部橫帶清空，且下方 (BC/BR/BL) 出現垂直下降線，或已飛過右邊界 (R空、L有線)
                    vertex_reached = (top_band < BAND_EMPTY_THRESH) and (active[7] or active[8] or active[6])
                    slight_overshoot = (right_band < 0.015) and (top_band < 0.03) and (active[3] or active[6])
                    turn_cond = vertex_reached or slight_overshoot
                    next_dir = "DOWN"

                elif move_dir == "DOWN":
                    up_speed = -DOWN_SPEED
                    active_err = strip_err_x
                    center_out = center_pid.update(active_err)
                    # 限制向左修正幅度，避免被左側斜線拉去切捷徑
                    lr_speed = int(max(-6, min(14, center_out)))
                    turn_cond = (bottom_band < BAND_EMPTY_THRESH) and (active[3] or active[4] or active[0])
                    next_dir = "LEFT"

                elif move_dir == "LEFT":
                    lr_speed = -LEFT_SPEED
                    active_err = strip_err_y
                    center_out = center_pid.update(active_err)
                    up_speed = center_out
                    turn_cond = False
                    next_dir = "LEFT"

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