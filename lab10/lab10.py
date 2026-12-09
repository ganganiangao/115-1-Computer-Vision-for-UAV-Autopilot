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
# 賽道參數微調區
# ==========================================
FORCE_TRACK_MODE = "AUTO"    # "AUTO": 依看到的 ID 自動切換 | "RECT": 強制 ID 2 直線賽道 | "TRIANGLE": 強制 ID 4 斜線賽道
RECT_ARUCO_ID = 2            # 90% 水平/垂直賽道 ArUco ID
TRI_ARUCO_ID = 4             # 10% 斜線賽道 ArUco ID

WALL_TARGET_DIST = 85.0      # 起飛/降落對準牆上 ArUco 的目標距離 (cm)
MARKER_LENGTH = 15.0         # ArUco 實際邊長 (cm)

LINE_SPEED = 18              # 沿黑線巡航的主速度 (建議 15~22)
CENTER_KP = 0.12             # 九宮格中心質心微調增益 (防止走歪脫線)
CELL_FILL_THRESH = 0.08      # 九宮格單格黑線像素佔比門檻 (超過代表該格有線)
MIN_LEAVE_TIME = 6.0         # 起飛離開 ArUco 後，至少飛幾秒才允許再次觸發降落 (防誤判)


# BlackThresh：數值往下拉可濾掉深色木紋。
# MorphKernel：數值往上拉可侵蝕掉細長雜訊線條
# 賽道參數微調區
BLACK_THRESH = 63            # 現場實測最佳二值化門檻
MORPH_KERNEL = 7             # 現場實測最佳侵蝕/膨脹核大小

# ==========================================
# 狀態機定義
# ==========================================
# 0: 等待起飛 / 尋找牆上 ArUco (ID 2 或 ID 4)
# 1: 對準牆上 ArUco (距離與中心對齊)
# 2: 沿黑線巡航 (九宮格控制 + 防回頭狀態機)
# 3: 回到終點 ArUco，對準並降落
# 4: 已降落，任務完成

is_flying = False
current_state = 0
track_mode = "RECT"          # 執行期實際使用的模式 ("RECT" 或 "TRIANGLE")
active_aruco_id = RECT_ARUCO_ID
move_dir = "RIGHT"           # 當前追線方向: RIGHT, UP, LEFT, DOWN, UP_RIGHT
track_start_time = 0.0


class SimplePID:
    def __init__(self, kp, ki, kd, min_output=10, max_output=25):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.min_output = min_output
        self.max_output = max_output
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
        self.integral = max(-50.0, min(50.0, self.integral + error * dt))
        derivative = (error - self.prev_error) / dt
        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)

        self.prev_error = error
        self.prev_time = current_time

        if abs(error) > 3.0:
            if 0 < output < self.min_output:
                output = self.min_output
            elif -self.min_output < output < 0:
                output = -self.min_output

        max_lim = custom_max if custom_max is not None else self.max_output
        return int(max(-max_lim, min(max_lim, output)))


def async_takeoff(drone):
    global is_flying
    try:
        drone.takeoff()
        is_flying = True
        print("[INFO] Takeoff complete")
    except Exception as e:
        print(f"[Takeoff Error] {e}")


def async_land(drone):
    global is_flying
    try:
        drone.send_rc_control(0, 0, 0, 0)
        time.sleep(0.2)
        drone.land()
        is_flying = False
        print("[INFO] Land complete")
    except Exception as e:
        print(f"[Land Error] {e}")


def keyboard(drone, key):
    global is_flying, current_state, track_mode, active_aruco_id, move_dir, track_start_time
    speed = 40
    if key == ord("1") and not is_flying:
        threading.Thread(target=async_takeoff, args=(drone,), daemon=True).start()
    elif key == ord("2") and is_flying:
        threading.Thread(target=async_land, args=(drone,), daemon=True).start()
    elif key == ord("3"):
        drone.send_rc_control(0, 0, 0, 0)
        print("[MANUAL] Emergency Hover Stop!")
    elif key == ord("r"):
        current_state = 0
        move_dir = "RIGHT" if track_mode == "RECT" else "UP_RIGHT"
        print("[INFO] State reset to 0")
    elif key == ord("m"):
        # 手動切換直線(ID 2) / 斜線(ID 4)模式
        if track_mode == "RECT":
            track_mode = "TRIANGLE"
            active_aruco_id = TRI_ARUCO_ID
            move_dir = "UP_RIGHT"
        else:
            track_mode = "RECT"
            active_aruco_id = RECT_ARUCO_ID
            move_dir = "RIGHT"
        print(f"[MANUAL] Switched to {track_mode} (ArUco ID {active_aruco_id})")
    elif key == ord("n"):
        current_state += 1
        if current_state == 2:
            track_start_time = time.time()
            move_dir = "RIGHT" if track_mode == "RECT" else "UP_RIGHT"
        print(f"[MANUAL] Forced jump to STATE {current_state}")
    elif key == ord("w"):
        drone.send_rc_control(0, speed, 0, 0)
    elif key == ord("s"):
        drone.send_rc_control(0, -speed, 0, 0)
    elif key == ord("a"):
        drone.send_rc_control(-speed, 0, 0, 0)
    elif key == ord("d"):
        drone.send_rc_control(speed, 0, 0, 0)
    elif key == ord("x"):
        drone.send_rc_control(0, 0, speed, 0)
    elif key == ord("z"):
        drone.send_rc_control(0, 0, -speed, 0)
    elif key == ord("c"):
        drone.send_rc_control(0, 0, 0, 45)
    elif key == ord("v"):
        drone.send_rc_control(0, 0, 0, -45)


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
    """
    針對牆面木紋的影像前處理：
    1. 灰階 + 低門檻反向二值化 (只留真正純黑的膠帶)
    2. 遮蔽 ArUco 區域，避免標籤黑框干擾九宮格
    3. Morphological Opening (先侵蝕去掉細木紋，再膨脹還原黑線)
    """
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


def analyze_nine_grid(mask, display_frame):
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

    for r in range(3):
        for c in range(3):
            x1 = margin_x + c * cw
            y1 = margin_y + r * ch
            x2 = x1 + cw
            y2 = y1 + ch

            cell = mask[y1:y2, x1:x2]
            fill_ratio = cv2.countNonZero(cell) / float(cw * ch)
            is_on = fill_ratio >= CELL_FILL_THRESH
            ratios.append(fill_ratio)
            active.append(is_on)

            color = (0, 0, 255) if is_on else (120, 120, 120)
            thickness = 2 if is_on else 1
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, thickness)

    roi = mask[margin_y:margin_y + roi_h, margin_x:margin_x + roi_w]
    M = cv2.moments(roi)
    err_x, err_y = 0.0, 0.0
    if M["m00"] > 0:
        cx = int(M["m10"] / M["m00"]) + margin_x
        cy = int(M["m01"] / M["m00"]) + margin_y
        cv2.circle(display_frame, (cx, cy), 6, (255, 0, 255), -1)
        err_x = cx - (w / 2.0)
        err_y = (h / 2.0) - cy

    return active, ratios, err_x, err_y


def main():
    global current_state, track_mode, active_aruco_id, move_dir, track_start_time

    if FORCE_TRACK_MODE == "TRIANGLE":
        track_mode = "TRIANGLE"
        active_aruco_id = TRI_ARUCO_ID
        move_dir = "UP_RIGHT"
    else:
        track_mode = "RECT"
        active_aruco_id = RECT_ARUCO_ID
        move_dir = "RIGHT"

    fs = cv2.FileStorage("calibration_result.xml", cv2.FILE_STORAGE_READ)
    intrinsic = fs.getNode("intrinsic").mat()
    distortion = fs.getNode("distortion").mat()
    fs.release()

    if intrinsic is None or distortion is None:
        print("[ERROR] 無法讀取 calibration_result.xml！")
        return

    x_pid = SimplePID(kp=0.45, ki=0.0, kd=0.05, min_output=10, max_output=25)
    y_pid = SimplePID(kp=0.65, ki=0.0, kd=0.05, min_output=12, max_output=25)
    z_pid = SimplePID(kp=0.85, ki=0.0, kd=0.05, min_output=12, max_output=25)
    yaw_pid = SimplePID(kp=2.0, ki=0.0, kd=0.05, min_output=10, max_output=25)

    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    parameters = aruco.DetectorParameters_create()

    cv2.namedWindow("Tuning")
    cv2.createTrackbar("BlackThresh", "Tuning", BLACK_THRESH, 150, lambda x: None)
    cv2.createTrackbar("MorphKernel", "Tuning", MORPH_KERNEL, 21, lambda x: None)

    drone = Tello()
    drone.connect()
    print(f"[SYSTEM] Tello Connected | Battery: {drone.get_battery()}%")
    print("快捷鍵: [1]起飛 [2]降落 [3]急停 [m]切換直線(ID2)/斜線(ID4) [r]重置 [n]跳下一狀態")
    drone.streamon()
    time.sleep(2)
    frame_read = drone.get_frame_read()

    target_reached_counter = 0

    try:
        while True:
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
            line_mask = preprocess_wall_line(display_frame, corners, thresh_val, morph_size)
            active, ratios, line_err_x, line_err_y = analyze_nine_grid(line_mask, display_frame)

            lr_speed, fwd_speed, up_speed, yaw_speed = 0, 0, 0, 0
            status_text = "Waiting..."

            # ==========================================================
            # State 0 & 1: 尋找並對準牆上 ArUco (ID 2 = 直線, ID 4 = 斜線)
            # ==========================================================
            if current_state in [0, 1]:
                # 若為 AUTO 且還在 State 0，同時偵測 ID 2 與 ID 4
                if current_state == 0 and FORCE_TRACK_MODE == "AUTO" and ids is not None:
                    flat_ids = ids.flatten()
                    if RECT_ARUCO_ID in flat_ids:
                        track_mode = "RECT"
                        active_aruco_id = RECT_ARUCO_ID
                        move_dir = "RIGHT"
                    elif TRI_ARUCO_ID in flat_ids:
                        track_mode = "TRIANGLE"
                        active_aruco_id = TRI_ARUCO_ID
                        move_dir = "UP_RIGHT"

                found, rvec, tvec, x_err, y_err, dist, yaw_deg = get_marker_pose(
                    corners, ids, active_aruco_id, MARKER_LENGTH, intrinsic, distortion
                )
                if found:
                    if current_state == 0:
                        print(f"[STATE] 鎖定 ArUco ID {active_aruco_id} -> 模式: {track_mode}")
                    current_state = 1
                    aruco.drawAxis(display_frame, intrinsic, distortion, rvec, tvec, 10)
                    z_err = dist - WALL_TARGET_DIST
                    yaw_diff = (yaw_deg - 180 + 180) % 360 - 180

                    lr_speed = x_pid.update(x_err)
                    up_speed = y_pid.update(y_err)
                    fwd_speed = z_pid.update(z_err)
                    yaw_speed = yaw_pid.update(yaw_diff)

                    is_aligned = (
                        (abs(z_err) <= 10.0)
                        and (abs(x_err) <= 10.0)
                        and (abs(y_err) <= 10.0)
                        and (abs(yaw_diff) <= 10.0)
                    )
                    target_reached_counter = target_reached_counter + 1 if is_aligned else max(0, target_reached_counter - 1)
                    status_text = f"S1[{track_mode} ID:{active_aruco_id}] Dist:{dist:.1f}cm ({target_reached_counter}/15)"

                    if is_flying and target_reached_counter >= 15:
                        target_reached_counter = 0
                        x_pid.reset(); y_pid.reset(); z_pid.reset(); yaw_pid.reset()
                        move_dir = "RIGHT" if track_mode == "RECT" else "UP_RIGHT"
                        track_start_time = time.time()
                        current_state = 2
                        print(f"[STATE] ID {active_aruco_id} 對齊完成 -> 進入 STATE 2 ({track_mode}: {move_dir})")
                else:
                    target_label = f"ID {RECT_ARUCO_ID} or {TRI_ARUCO_ID}" if (current_state == 0 and FORCE_TRACK_MODE == "AUTO") else f"ID {active_aruco_id}"
                    status_text = f"S0/1: Searching ArUco {target_label}..."

            # ==========================================================
            # State 2: 九宮格追線 + 防回頭狀態機
            # 九宮格索引: 0:TL, 1:TC, 2:TR | 3:ML, 4:MC, 5:MR | 6:BL, 7:BC, 8:BR
            # ==========================================================
            elif current_state == 2:
                elapsed = time.time() - track_start_time

                found_end, _, _, x_err, y_err, dist, _ = get_marker_pose(
                    corners, ids, active_aruco_id, MARKER_LENGTH, intrinsic, distortion
                )
                if found_end and elapsed > MIN_LEAVE_TIME:
                    print(f"[STATE] 偵測到終點 ArUco ID {active_aruco_id} -> 進入 STATE 3 降落對齊")
                    target_reached_counter = 0
                    current_state = 3
                    continue

                # --- 90% 水平/垂直矩形賽道 (ID 2) ---
                if track_mode == "RECT":
                    if move_dir == "RIGHT":
                        lr_speed = LINE_SPEED
                        up_speed = int(max(-12, min(12, line_err_y * CENTER_KP)))
                        if not active[5] and active[1]:
                            move_dir = "UP"
                            print("[TURN] RIGHT -> UP")

                    elif move_dir == "UP":
                        up_speed = LINE_SPEED
                        lr_speed = int(max(-12, min(12, line_err_x * CENTER_KP)))
                        if not active[1] and active[3]:
                            move_dir = "LEFT"
                            print("[TURN] UP -> LEFT")

                    elif move_dir == "LEFT":
                        lr_speed = -LINE_SPEED
                        up_speed = int(max(-12, min(12, line_err_y * CENTER_KP)))
                        if not active[3] and active[7]:
                            move_dir = "DOWN"
                            print("[TURN] LEFT -> DOWN")

                    elif move_dir == "DOWN":
                        up_speed = -LINE_SPEED
                        lr_speed = int(max(-12, min(12, line_err_x * CENTER_KP)))
                        if not active[7] and active[5]:
                            move_dir = "RIGHT"
                            print("[TURN] DOWN -> RIGHT")

                # --- 10% 斜線三角形賽道 (ID 4) ---
                elif track_mode == "TRIANGLE":
                    if move_dir == "UP_RIGHT":
                        lr_speed = LINE_SPEED + int(max(-8, min(8, line_err_x * 0.08)))
                        up_speed = int(LINE_SPEED * 0.75) + int(max(-8, min(8, line_err_y * 0.08)))
                        if not active[2] and active[7]:
                            move_dir = "DOWN"
                            print("[TURN] UP_RIGHT -> DOWN")

                    elif move_dir == "DOWN":
                        up_speed = -LINE_SPEED
                        lr_speed = int(max(-12, min(12, line_err_x * CENTER_KP)))
                        if not active[7] and active[3]:
                            move_dir = "LEFT"
                            print("[TURN] DOWN -> LEFT")

                    elif move_dir == "LEFT":
                        lr_speed = -LINE_SPEED
                        up_speed = int(max(-12, min(12, line_err_y * CENTER_KP)))

                status_text = f"S2[{track_mode} ID:{active_aruco_id}] Dir:{move_dir} | T:{elapsed:.1f}s"

            # ==========================================================
            # State 3: 看到終點 ArUco，對準後垂直降落
            # ==========================================================
            elif current_state == 3:
                found, rvec, tvec, x_err, y_err, dist, yaw_deg = get_marker_pose(
                    corners, ids, active_aruco_id, MARKER_LENGTH, intrinsic, distortion
                )
                if found:
                    aruco.drawAxis(display_frame, intrinsic, distortion, rvec, tvec, 10)
                    z_err = dist - WALL_TARGET_DIST
                    lr_speed = x_pid.update(x_err)
                    up_speed = y_pid.update(y_err)
                    fwd_speed = z_pid.update(z_err)

                    is_centered = (abs(x_err) <= 12.0) and (abs(y_err) <= 12.0)
                    target_reached_counter = target_reached_counter + 1 if is_centered else max(0, target_reached_counter - 1)
                    status_text = f"S3[Align ID:{active_aruco_id}] ({target_reached_counter}/10)"

                    if is_flying and target_reached_counter >= 10:
                        current_state = 4
                        print(f"[STATE] 到達終點 ID {active_aruco_id}，執行降落！")
                        threading.Thread(target=async_land, args=(drone,), daemon=True).start()
                else:
                    if move_dir == "RIGHT":
                        lr_speed = 12
                    elif move_dir == "LEFT":
                        lr_speed = -12
                    status_text = f"S3: Searching End ID {active_aruco_id}..."

            elif current_state == 4:
                status_text = "S4: Landed. Track Complete!"

            cv2.putText(display_frame, f"State: {current_state} | Mode: {track_mode} (ID {active_aruco_id}) | Dir: {move_dir}",
                        (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 0), 2)
            cv2.putText(display_frame, status_text,
                        (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.putText(display_frame, f"RC: [LR:{lr_speed}, FB:{fwd_speed}, UD:{up_speed}, YAW:{-yaw_speed}]",
                        (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            cv2.imshow("Lab10 Wall Line Follower", display_frame)
            cv2.imshow("Binary Mask (No Wood Grain)", line_mask)

            key = cv2.waitKey(1) & 0xFF
            if key != 255 and key != -1:
                if key == 27:
                    threading.Thread(target=async_land, args=(drone,), daemon=True).start()
                    time.sleep(1)
                    break
                keyboard(drone, key)
            else:
                if is_flying and current_state < 4:
                    drone.send_rc_control(lr_speed, fwd_speed, up_speed, -yaw_speed)

    except KeyboardInterrupt:
        drone.land()
    finally:
        drone.send_rc_control(0, 0, 0, 0)
        drone.streamoff()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()