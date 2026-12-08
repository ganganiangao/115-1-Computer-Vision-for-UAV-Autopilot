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
# 直線賽道參數微調區 (ArUco ID 2)
# ==========================================
ARUCO_ID = 2                 # 直線賽道 ArUco ID
MARKER_LENGTH = 15.0         # ArUco 實際邊長 (cm)
WALL_TARGET_DIST = 95.0      # 起飛/降落對準牆上 ArUco 的目標距離 (從 85 提高至 95 cm 增加緩衝)

BLACK_THRESH = 63            # 現場實測二值化門檻
MORPH_KERNEL = 7             # 現場實測侵蝕/膨脹核大小

LINE_SPEED = 18              # 沿黑線巡航主速度 (建議 15~22)
CENTER_KP = 0.14             # 九宮格中心質心微調增益 (防止走歪脫線)
DIST_LINE_KP = 2.2           # 追線時依黑線粗細維持離牆距離的增益 (正值=太近會後退)
CELL_FILL_THRESH = 0.08      # 九宮格單格黑線像素佔比門檻

MIN_LEAVE_TIME = 6.0         # 離開起點後，至少飛幾秒才允許再次偵測終點降落
MIN_SEGMENT_TIME = 1.5       # 每次轉向後，至少飛幾秒才允許偵測下一個轉角
TURN_CONFIRM_FRAMES = 5      # 轉角條件需連續成立幾幀才真正轉向

# ==========================================
# 狀態機定義
# ==========================================
# 0: 等待起飛 / 尋找牆上 ArUco ID 2
# 1: 對準牆上 ArUco ID 2 (距離、水平/垂直中心、偏航角)
# 2: 沿黑線巡航 (RIGHT -> UP -> LEFT -> DOWN -> RIGHT)
# 3: 回到終點 ArUco ID 2，對準並降落
# 4: 已降落，任務完成

is_flying = False
is_busy_cmd = False
dry_run = False              # 按 [t] 切換地面模擬模式 (不轉馬達測試狀態機)
current_state = 0
move_dir = "RIGHT"
track_start_time = 0.0
segment_start_time = 0.0
turn_counter = 0
target_line_radius = 0.0     # 在 State 1 對齊完成時記錄的黑線基準半徑 (px)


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
    global is_flying, is_busy_cmd, current_state, move_dir, turn_counter
    if is_busy_cmd or is_flying:
        return
    is_busy_cmd = True
    try:
        current_state = 0
        move_dir = "RIGHT"
        turn_counter = 0
        drone.takeoff()
        is_flying = True
        print("[INFO] Takeoff complete (State reset to 0)")
    except Exception as e:
        print(f"[Takeoff Error] {e}")
    finally:
        is_busy_cmd = False


def async_land(drone):
    global is_flying, is_busy_cmd
    if is_busy_cmd:
        return
    is_busy_cmd = True
    try:
        drone.send_rc_control(0, 0, 0, 0)
        time.sleep(0.2)
        drone.land()
        is_flying = False
        print("[INFO] Land complete")
    except Exception as e:
        print(f"[Land Error] {e}")
    finally:
        is_busy_cmd = False


def switch_direction(new_dir):
    global move_dir, segment_start_time, turn_counter
    print(f"[TURN] {move_dir} -> {new_dir}")
    move_dir = new_dir
    segment_start_time = time.time()
    turn_counter = 0


def keyboard(drone, key):
    global is_flying, dry_run, current_state, move_dir, track_start_time, segment_start_time, turn_counter
    # 與 m1.py 完全一致的手動控制速度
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
        print("[MANUAL] Emergency Hover Stop!")
    elif key == ord("t"):
        dry_run = not dry_run
        current_state = 0
        move_dir = "RIGHT"
        turn_counter = 0
        print(f"[TEST] 地面模擬模式 (Dry-Run): {'開啟' if dry_run else '關閉'}")
    elif key == ord("r"):
        current_state = 0
        move_dir = "RIGHT"
        turn_counter = 0
        print("[INFO] State reset to 0")
    elif key == ord("n"):
        current_state += 1
        if current_state == 2:
            now = time.time()
            track_start_time = now
            segment_start_time = now
            move_dir = "RIGHT"
            turn_counter = 0
        print(f"[MANUAL] Forced jump to STATE {current_state}")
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

    # 遮蔽 ArUco 區域，避免標籤黑框干擾九宮格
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
    同時透過 distanceTransform 計算黑線半徑 (px) 用於離牆距離控制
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

    # 計算黑線厚度半徑 (取第 95 百分位數避免偶發雜訊點影響)
    line_radius = 0.0
    if cv2.countNonZero(roi) > 50:
        dist_tf = cv2.distanceTransform(roi, cv2.DIST_L2, 5)
        nonzero_vals = dist_tf[dist_tf > 0]
        if len(nonzero_vals) > 0:
            line_radius = float(np.percentile(nonzero_vals, 95))

    return active, ratios, err_x, err_y, line_radius


def main():
    global current_state, move_dir, track_start_time, segment_start_time, turn_counter, target_line_radius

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
    print("快捷鍵: [1]起飛 [2]降落 [3]急停 [t]地面模擬 [r]重置 [n]跳下一狀態 [ESC]緊降")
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
            active, ratios, line_err_x, line_err_y, line_radius = analyze_nine_grid(line_mask, display_frame)

            lr_speed, fwd_speed, up_speed, yaw_speed = 0, 0, 0, 0
            status_text = "Waiting..."

            # ==========================================================
            # State 0 & 1: 尋找並對準牆上 ArUco ID 2
            # ==========================================================
            if current_state in [0, 1]:
                found, rvec, tvec, x_err, y_err, dist, yaw_deg = get_marker_pose(
                    corners, ids, ARUCO_ID, MARKER_LENGTH, intrinsic, distortion
                )
                if found:
                    if current_state == 0:
                        print(f"[STATE] 鎖定 ArUco ID {ARUCO_ID} -> 開始對齊")
                    current_state = 1
                    aruco.drawAxis(display_frame, intrinsic, distortion, rvec, tvec, 10)
                    z_err = dist - WALL_TARGET_DIST
                    yaw_diff = (yaw_deg - 180 + 180) % 360 - 180

                    lr_speed = x_pid.update(x_err)
                    up_speed = y_pid.update(y_err)
                    fwd_speed = z_pid.update(z_err)
                    yaw_speed = -yaw_pid.update(yaw_diff)

                    is_aligned = (
                        (abs(z_err) <= 15.0)
                        and (abs(x_err) <= 15.0)
                        and (abs(y_err) <= 15.0)
                        and (abs(yaw_diff) <= 15.0)
                    )
                    target_reached_counter = target_reached_counter + 1 if is_aligned else max(0, target_reached_counter - 1)
                    status_text = f"S1[Align] Z:{dist:.0f} X:{x_err:.0f} Y:{y_err:.0f} ({target_reached_counter}/8)"

                    if (is_flying or dry_run) and target_reached_counter >= 8:
                        target_reached_counter = 0
                        turn_counter = 0
                        x_pid.reset(); y_pid.reset(); z_pid.reset(); yaw_pid.reset()
                        move_dir = "RIGHT"
                        # 記錄起點離牆 95cm 時的黑線基準半徑 (若當下沒看到線則給預設值 11.0 px)
                        target_line_radius = line_radius if line_radius > 3.0 else 11.0
                        now = time.time()
                        track_start_time = now
                        segment_start_time = now
                        current_state = 2
                        print(f"[STATE] 對齊完成 -> 進入 STATE 2 (基準線半徑: {target_line_radius:.1f}px)")
                else:
                    status_text = f"S{current_state}: Searching ArUco ID {ARUCO_ID}..."

            # ==========================================================
            # State 2: 九宮格追線 + 黑線粗細定距控制
            # ==========================================================
            elif current_state == 2:
                now = time.time()
                elapsed = now - track_start_time
                seg_elapsed = now - segment_start_time
                can_turn = seg_elapsed >= MIN_SEGMENT_TIME

                # 繞完一圈回到起點 ArUco ID 2
                found_end, _, _, _, _, _, _ = get_marker_pose(
                    corners, ids, ARUCO_ID, MARKER_LENGTH, intrinsic, distortion
                )
                if found_end and elapsed > MIN_LEAVE_TIME:
                    print(f"[STATE] 偵測到終點 ArUco ID {ARUCO_ID} -> 進入 STATE 3 降落對齊")
                    target_reached_counter = 0
                    current_state = 3
                    continue

                # 依黑線半徑維持離牆距離 (設 ±1.5px 死區避免前後抖動)
                if line_radius > 3.0 and target_line_radius > 0:
                    rad_err = target_line_radius - line_radius  # 負值代表線變粗(太近) -> 需後退
                    if abs(rad_err) > 1.5:
                        fwd_speed = int(max(-16, min(12, rad_err * DIST_LINE_KP)))

                if move_dir == "RIGHT":
                    lr_speed = LINE_SPEED
                    up_speed = int(max(-12, min(12, line_err_y * CENTER_KP)))
                    # 右方(MR=5)已無黑線，且上方(TC=1 或 TR=2)出現垂直黑線 -> 轉向上
                    if can_turn and (not active[5]) and (active[1] or active[2]):
                        turn_counter += 1
                        if turn_counter >= TURN_CONFIRM_FRAMES:
                            switch_direction("UP")
                    else:
                        turn_counter = 0

                elif move_dir == "UP":
                    up_speed = LINE_SPEED
                    lr_speed = int(max(-12, min(12, line_err_x * CENTER_KP)))
                    # 上方(TC=1)已無黑線，且左方(ML=3 或 TL=0)出現水平黑線 -> 轉向左
                    if can_turn and (not active[1]) and (active[3] or active[0]):
                        turn_counter += 1
                        if turn_counter >= TURN_CONFIRM_FRAMES:
                            switch_direction("LEFT")
                    else:
                        turn_counter = 0

                elif move_dir == "LEFT":
                    lr_speed = -LINE_SPEED
                    up_speed = int(max(-12, min(12, line_err_y * CENTER_KP)))
                    # 左方(ML=3)已無黑線，且下方(BC=7 或 BL=6)出現垂直黑線 -> 轉向下
                    if can_turn and (not active[3]) and (active[7] or active[6]):
                        turn_counter += 1
                        if turn_counter >= TURN_CONFIRM_FRAMES:
                            switch_direction("DOWN")
                    else:
                        turn_counter = 0

                elif move_dir == "DOWN":
                    up_speed = -LINE_SPEED
                    lr_speed = int(max(-12, min(12, line_err_x * CENTER_KP)))
                    # 下方(BC=7)已無黑線，且右方(MR=5 或 BR=8)出現水平黑線 -> 轉向右回到 ArUco
                    if can_turn and (not active[7]) and (active[5] or active[8]):
                        turn_counter += 1
                        if turn_counter >= TURN_CONFIRM_FRAMES:
                            switch_direction("RIGHT")
                    else:
                        turn_counter = 0

                status_text = f"S2[Dir:{move_dir}] Rad:{line_radius:.1f}/{target_line_radius:.1f}px | Turn:{turn_counter}/{TURN_CONFIRM_FRAMES}"

            # ==========================================================
            # State 3: 看到終點 ArUco ID 2，對準後垂直降落
            # ==========================================================
            elif current_state == 3:
                found, rvec, tvec, x_err, y_err, dist, _ = get_marker_pose(
                    corners, ids, ARUCO_ID, MARKER_LENGTH, intrinsic, distortion
                )
                if found:
                    aruco.drawAxis(display_frame, intrinsic, distortion, rvec, tvec, 10)
                    z_err = dist - WALL_TARGET_DIST
                    lr_speed = x_pid.update(x_err)
                    up_speed = y_pid.update(y_err)
                    fwd_speed = z_pid.update(z_err)

                    is_centered = (abs(x_err) <= 12.0) and (abs(y_err) <= 12.0)
                    target_reached_counter = target_reached_counter + 1 if is_centered else max(0, target_reached_counter - 1)
                    status_text = f"S3[Align Land ID:{ARUCO_ID}] ({target_reached_counter}/10)"

                    if (is_flying or dry_run) and target_reached_counter >= 10:
                        current_state = 4
                        if dry_run:
                            print(f"[DRY-RUN] 到達終點 ID {ARUCO_ID}，模擬降落完成！")
                        else:
                            print(f"[STATE] 到達終點 ID {ARUCO_ID}，執行降落！")
                            threading.Thread(target=async_land, args=(drone,), daemon=True).start()
                else:
                    if move_dir == "RIGHT":
                        lr_speed = 12
                    elif move_dir == "LEFT":
                        lr_speed = -12
                    status_text = f"S3: Searching End ID {ARUCO_ID}..."

            elif current_state == 4:
                status_text = "S4: Landed. Track Complete!"

            mode_tag = "DRY-RUN" if dry_run else ("FLYING" if is_flying else "IDLE")
            cv2.putText(display_frame, f"[{mode_tag}] State: {current_state} | Dir: {move_dir}",
                        (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 0), 2)
            cv2.putText(display_frame, status_text,
                        (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.putText(display_frame, f"RC: [LR:{lr_speed}, FB:{fwd_speed}, UD:{up_speed}, YAW:{-yaw_speed}]",
                        (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            cv2.imshow("Lab10 Rect Line Follower", display_frame)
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