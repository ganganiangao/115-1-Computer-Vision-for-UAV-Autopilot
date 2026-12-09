import logging
import threading
import time
import cv2
import cv2.aruco as aruco
import numpy as np
from djitellopy import Tello

# 抑制 djitellopy 發送 RC 指令時的終端機洗版 log
logging.getLogger("djitellopy").setLevel(logging.WARNING)

# ==========================================
# 賽道與辨識參數設定
# ==========================================
# 賽道類型："RECTANGLE" (起終點 ArUco ID = 2) 或 "TRIANGLE" (起終點 ArUco ID = 4)
TRACK_TYPE = "RECTANGLE"
TRACK_TARGET_IDS = {
    "RECTANGLE": 2,
    "TRIANGLE": 4,
}

MARKER_LENGTH_CM = 15.0       # ArUco 實際邊長 (cm)
BLACK_LINE_THRESH = 65        # 黑線灰階門檻（越小越嚴格，依牆面光線調整）
ACTIVE_RATIO_THRESH = 0.08    # 單一 3x3 格子內黑線像素佔比門檻
TARGET_ARUCO_DIST_CM = 90.0   # 對齊牆上起/終點 ArUco 的目標距離 (cm)
T_JUNCTION_PREFER = "RIGHT_OR_UP"  # T 字路口優先方向: "RIGHT_OR_UP" 或 "LEFT_OR_UP"

# 狀態機常數
STATE_TAKEOFF_ALIGN = 0   # 起飛並對齊起點 ArUco
STATE_FOLLOW_LINE = 1     # 沿牆面黑線飛行（不可回頭，遇終點 ArUco 準備降落）
STATE_LANDING = 2         # 降落中 / 已完成

is_flying = False
current_state = STATE_TAKEOFF_ALIGN
is_executing_maneuver = False
manual_override_until = 0.0  # 手動按鍵觸發後的短暫接管時間戳記


""" 輕量且具備最低死區補償的 PID 控制器 """
class SimplePID:
    def __init__(self, kp, ki, kd, min_output=12, max_output=28):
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
        dt = current_time - self.prev_time
        if dt <= 0.001:
            dt = 0.001

        self.integral += error * dt
        self.integral = max(-50.0, min(50.0, self.integral))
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


def async_takeoff(drone: Tello):
    global is_flying
    try:
        drone.takeoff()
        is_flying = True
        print("[INFO] Takeoff complete")
    except Exception as e:
        print(f"[Takeoff Error] {e}")


def async_land(drone: Tello):
    global is_flying, current_state
    try:
        drone.send_rc_control(0, 0, 0, 0)
        time.sleep(0.2)
        drone.land()
        is_flying = False
        current_state = STATE_LANDING
        print("[INFO] Land complete")
    except Exception as e:
        print(f"[Land Error] {e}")


def execute_maneuver(drone: Tello, actions, next_state=None):
    """
    執行循序離散動作（開迴路過渡動作）
    支援指令: right, left, forward, back, up, down, cw, ccw
    """
    global is_executing_maneuver, current_state
    is_executing_maneuver = True
    drone.send_rc_control(0, 0, 0, 0)
    time.sleep(0.25)

    for action, val in actions:
        if not is_flying:
            break
        if action in ["cw", "ccw"]:
            if val < 1:
                print(f"[MANEUVER WARN] {action} 旋轉角度 {val} < 1 度，略過此動作")
                continue
        else:
            if val < 20:
                print(f"[MANEUVER WARN] {action} 位移距離 {val} < 20 cm，略過此動作")
                continue

        try:
            print(f"[MANEUVER] Executing {action} {val}...")
            if action == "right":
                drone.move_right(val)
            elif action == "left":
                drone.move_left(val)
            elif action == "forward":
                drone.move_forward(val)
            elif action == "back":
                drone.move_back(val)
            elif action == "up":
                drone.move_up(val)
            elif action == "down":
                drone.move_down(val)
            elif action == "cw":
                drone.rotate_clockwise(val)
            elif action == "ccw":
                drone.rotate_counter_clockwise(val)
            time.sleep(0.25)
        except Exception as e:
            print(f"[MANEUVER ERROR] {e}")

    drone.send_rc_control(0, 0, 0, 0)
    if next_state is not None:
        current_state = next_state
    is_executing_maneuver = False
    print(f"[STATE] Transitioned to STATE {current_state}")


"""
#  手動控制
=========================== [ 快捷鍵速查表 ] ===========================
  【飛行狀態】          【鍵盤佈局對照】              【賽道除錯救援】
   [1] 起飛                [w] 前進                    [r] 狀態重置為 0
   [2] 降落        [a] 左移         [d] 右移           [b] 狀態退回上一關
   [3] 急停懸停            [s] 後退                    [n] 強制跳下一關
   [ESC] 緊降退出
  ---------------------------------------------------------------------
  【高度與轉向】        【狀態查詢】
   [x] 上升              [5] 查詢高度
   [z] 下降              [6] 查詢電量
   [c] 順時針轉 45°(右轉)
   [v] 逆時針轉 45°(左轉)
=======================================================================
"""
def keyboard(drone: Tello, key: int):
    global is_flying, current_state, manual_override_until
    fb_speed = 45
    lf_speed = 45
    ud_speed = 50
    degree = 45

    if key == ord("1"):
        if not is_flying:
            current_state = STATE_TAKEOFF_ALIGN
            threading.Thread(target=async_takeoff, args=(drone,), daemon=True).start()
    elif key == ord("2"):
        if is_flying:
            threading.Thread(target=async_land, args=(drone,), daemon=True).start()
    elif key == ord("3"):
        manual_override_until = time.time() + 1.0
        drone.send_rc_control(0, 0, 0, 0)
        print("[MANUAL] Emergency Hover Stop!")
    elif key == ord("r"):
        current_state = STATE_TAKEOFF_ALIGN
        print("[INFO] State reset to 0 (TAKEOFF_ALIGN)")
    elif key == ord("n"):
        current_state = min(STATE_LANDING, current_state + 1)
        print(f"[MANUAL] Forced jump to STATE {current_state}")
    elif key == ord("b"):
        current_state = max(STATE_TAKEOFF_ALIGN, current_state - 1)
        print(f"[MANUAL] Forced back to STATE {current_state}")
    elif key == ord("w"):
        manual_override_until = time.time() + 0.35
        drone.send_rc_control(0, fb_speed, 0, 0)
    elif key == ord("s"):
        manual_override_until = time.time() + 0.35
        drone.send_rc_control(0, -fb_speed, 0, 0)
    elif key == ord("a"):
        manual_override_until = time.time() + 0.35
        drone.send_rc_control(-lf_speed, 0, 0, 0)
    elif key == ord("d"):
        manual_override_until = time.time() + 0.35
        drone.send_rc_control(lf_speed, 0, 0, 0)
    elif key == ord("x"):
        manual_override_until = time.time() + 0.35
        drone.send_rc_control(0, 0, ud_speed, 0)
    elif key == ord("z"):
        manual_override_until = time.time() + 0.35
        drone.send_rc_control(0, 0, -ud_speed, 0)
    elif key == ord("c"):
        manual_override_until = time.time() + 0.45
        drone.send_rc_control(0, 0, 0, degree)
    elif key == ord("v"):
        manual_override_until = time.time() + 0.45
        drone.send_rc_control(0, 0, 0, -degree)
    elif key == ord("5"):
        try:
            print("Height:", drone.get_height())
        except Exception as e:
            print(f"[Height Error] {e}")
    elif key == ord("6"):
        try:
            print("Battery:", drone.get_battery())
        except Exception as e:
            print(f"[Battery Error] {e}")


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
    rvec = rvecs[idx][0]
    tvec = tvecs[idx][0]

    x_err = float(tvec[0])
    y_err = float(-tvec[1])
    dist = float(tvec[2])

    R, _ = cv2.Rodrigues(rvec)
    Z_prime = np.dot(R, np.array([0, 0, 1]))
    yaw_deg = float(math.degrees(math.atan2(Z_prime[0], Z_prime[2])))
    return True, rvec, tvec, x_err, y_err, dist, yaw_deg


# ==========================================
# 前視牆面 2cm 黑線遮罩與 3x3 九宮格感測器
# ==========================================
def get_black_line_mask(undistorted_bgr: np.ndarray, black_thresh: int = BLACK_LINE_THRESH) -> np.ndarray:
    gray = cv2.cvtColor(undistorted_bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, black_thresh, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)


def compute_9cell_grid(mask: np.ndarray, active_ratio_thresh: float = ACTIVE_RATIO_THRESH):
    h, w = mask.shape
    r_edges = [0, h // 3, (2 * h) // 3, h]
    c_edges = [0, w // 3, (2 * w) // 3, w]

    grid_active = np.zeros((3, 3), dtype=bool)
    grid_ratios = np.zeros((3, 3), dtype=np.float32)

    for r in range(3):
        for c in range(3):
            cell = mask[r_edges[r] : r_edges[r + 1], c_edges[c] : c_edges[c + 1]]
            ratio = np.count_nonzero(cell) / float(cell.size)
            grid_ratios[r, c] = ratio
            grid_active[r, c] = ratio >= active_ratio_thresh

    return grid_active, grid_ratios


# 8 個外圍格在影像平面上的單位方向向量 (img_dx: +右/-左, img_dy: +下/-上)
CELL_DIRS = {
    (0, 0): np.array([-0.707, -0.707]),
    (0, 1): np.array([0.0, -1.0]),
    (0, 2): np.array([0.707, -0.707]),
    (1, 0): np.array([-1.0, 0.0]),
    (1, 2): np.array([1.0, 0.0]),
    (2, 0): np.array([-0.707, 0.707]),
    (2, 1): np.array([0.0, 1.0]),
    (2, 2): np.array([0.707, 0.707]),
}


def decide_wall_line_rc(grid_active: np.ndarray, grid_ratios: np.ndarray, last_dir: np.ndarray):
    """
    將 3x3 牆面黑線狀態轉為 Tello RC 速度 (lr_speed, fwd_speed, up_speed, yaw_speed)
    Tello RC 約定:
      lr_speed: -100~100 (+右, -左)
      fwd_speed: -100~100 (+前, -後)
      up_speed: -100~100 (+上, -下)
      yaw_speed: -100~100 (+順時針右轉, -逆時針左轉)
    """
    forward_candidates = []
    for (r, c), vec in CELL_DIRS.items():
        if not grid_active[r, c]:
            continue
        # 排除與前一步行進方向相反的「來時路」，確保不回頭
        if np.linalg.norm(last_dir) > 1e-3 and float(np.dot(vec, last_dir)) < -0.35:
            continue
        forward_candidates.append(((r, c), vec, float(grid_ratios[r, c])))

    # T 字路口 / 分岔判斷
    if len(forward_candidates) >= 2:
        vecs = [item[1] for item in forward_candidates]
        is_branch = any(
            np.dot(vecs[i], vecs[j]) < 0.25
            for i in range(len(vecs))
            for j in range(i + 1, len(vecs))
        )
        if is_branch:
            def branch_priority(item):
                _, v, ratio = item
                if T_JUNCTION_PREFER == "RIGHT_OR_UP":
                    return v[0] * 1.2 - v[1] * 1.0 + ratio
                return -v[0] * 1.2 - v[1] * 1.0 + ratio

            _, best_vec, _ = max(forward_candidates, key=branch_priority)
            norm = np.linalg.norm(best_vec)
            new_dir = best_vec / (norm + 1e-6)
            speed = 18.0
            lr = int(np.clip(speed * new_dir[0], -25, 25))
            up = int(np.clip(-speed * new_dir[1], -25, 25))
            return lr, 0, up, 0, new_dir

    # 一般直線 / 垂直線 / 斜線追蹤 + 置中微調
    if len(forward_candidates) > 0:
        sum_vec = np.zeros(2, dtype=np.float64)
        for _, vec, ratio in forward_candidates:
            sum_vec += vec * ratio
        norm = np.linalg.norm(sum_vec)
        new_dir = (sum_vec / norm) if norm > 1e-5 else last_dir
    else:
        new_dir = last_dir

    col_offset = float(np.sum(grid_ratios[:, 2]) - np.sum(grid_ratios[:, 0]))  # +偏右
    row_offset = float(np.sum(grid_ratios[2, :]) - np.sum(grid_ratios[0, :]))  # +偏下

    base_speed = 20.0
    kp_center = 16.0

    cmd_dx = base_speed * new_dir[0] + kp_center * col_offset
    cmd_dy = base_speed * new_dir[1] + kp_center * row_offset

    lr = int(np.clip(cmd_dx, -28, 28))
    up = int(np.clip(-cmd_dy, -28, 28))
    return lr, 0, up, 0, new_dir


def draw_grid_overlay(frame: np.ndarray, grid_active: np.ndarray, last_dir: np.ndarray):
    h, w, _ = frame.shape
    r_edges = [0, h // 3, (2 * h) // 3, h]
    c_edges = [0, w // 3, (2 * w) // 3, w]

    for r in range(3):
        for c in range(3):
            x1, y1 = c_edges[c], r_edges[r]
            x2, y2 = c_edges[c + 1], r_edges[r + 1]
            active = grid_active[r, c]
            color = (0, 255, 0) if active else (150, 150, 150)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2 if active else 1)
            cv2.putText(
                frame,
                f"{r},{c}:{'1' if active else '0'}",
                (x1 + 6, y1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )

    cx, cy = w // 2, h // 2
    end_pt = (int(cx + last_dir[0] * 60), int(cy + last_dir[1] * 60))
    cv2.arrowedLine(frame, (cx, cy), end_pt, (0, 165, 255), 2, tipLength=0.3)


def main():
    global current_state, is_executing_maneuver, is_flying

    target_marker_id = TRACK_TARGET_IDS.get(TRACK_TYPE, 2)

    fs = cv2.FileStorage("calibration_result.xml", cv2.FILE_STORAGE_READ)
    intrinsic = fs.getNode("intrinsic").mat()
    distortion = fs.getNode("distortion").mat()
    fs.release()

    if intrinsic is None or distortion is None:
        print("[ERROR] 無法讀取 calibration_result.xml，請確認檔案路徑！")
        return

    x_pid = SimplePID(kp=0.5, ki=0.0, kd=0.05, min_output=12, max_output=28)
    y_pid = SimplePID(kp=0.75, ki=0.0, kd=0.05, min_output=15, max_output=28)
    z_pid = SimplePID(kp=0.8, ki=0.0, kd=0.05, min_output=12, max_output=25)
    yaw_pid = SimplePID(kp=1.5, ki=0.0, kd=0.05, min_output=12, max_output=25)

    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    parameters = aruco.DetectorParameters_create()
    parameters.adaptiveThreshWinSizeMin = 3
    parameters.adaptiveThreshWinSizeMax = 23
    parameters.adaptiveThreshWinSizeStep = 5
    parameters.minMarkerPerimeterRate = 0.015

    drone = Tello()
    drone.connect()
    print("=" * 68)
    print(f"[SYSTEM] Tello Connected | Battery: {drone.get_battery()}%")
    print(f"[TRACK] Mode: {TRACK_TYPE} | Target ArUco ID: {target_marker_id}")
    print("快捷鍵: [1]起飛 [2]降落 [3]急停 [w/a/s/d] [x/z] [c/v] [5/6] [r/b/n] [ESC]")
    print("=" * 68)

    drone.streamon()
    time.sleep(2)
    frame_read = drone.get_frame_read()

    last_dir = np.array([0.0, 0.0], dtype=np.float64)
    aligned_counter = 0
    follow_start_time = 0.0

    try:
        while True:
            frame = frame_read.frame
            if frame is None:
                cv2.waitKey(1)
                continue

            raw_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            display_frame = cv2.undistort(raw_bgr, intrinsic, distortion)
            gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)

            corners, ids, _ = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)
            if ids is not None:
                aruco.drawDetectedMarkers(display_frame, corners, ids)

            mask = get_black_line_mask(display_frame)
            grid_active, grid_ratios = compute_9cell_grid(mask)
            draw_grid_overlay(display_frame, grid_active, last_dir)

            lr_speed, fwd_speed, up_speed, yaw_speed = 0, 0, 0, 0
            status_text = "Manual / Idle"

            is_manual_now = time.time() < manual_override_until

            if not is_executing_maneuver and not is_manual_now:
                found_target, rvec, tvec, x_err, y_err, dist, yaw_deg = get_marker_pose(
                    corners, ids, target_marker_id, MARKER_LENGTH_CM, intrinsic, distortion
                )
                if found_target:
                    aruco.drawAxis(display_frame, intrinsic, distortion, rvec, tvec, 10)

                if current_state == STATE_TAKEOFF_ALIGN:
                    if found_target:
                        z_err = dist - TARGET_ARUCO_DIST_CM
                        lr_speed = x_pid.update(x_err)
                        up_speed = y_pid.update(y_err)
                        fwd_speed = z_pid.update(z_err)
                        yaw_speed = yaw_pid.update(yaw_deg)

                        in_range = (abs(x_err) <= 12.0) and (abs(y_err) <= 12.0) and (abs(z_err) <= 15.0)
                        aligned_counter = aligned_counter + 1 if in_range else max(0, aligned_counter - 1)
                        status_text = f"S0 Align ID {target_marker_id} ({aligned_counter}/10) Dist:{dist:.1f}cm"

                        if is_flying and aligned_counter >= 10:
                            aligned_counter = 0
                            x_pid.reset()
                            y_pid.reset()
                            z_pid.reset()
                            yaw_pid.reset()
                            follow_start_time = time.time()
                            current_state = STATE_FOLLOW_LINE
                            print(f"[STATE] Aligned with ID {target_marker_id} -> FOLLOW_LINE")
                    else:
                        aligned_counter = max(0, aligned_counter - 1)
                        status_text = f"S0 Searching Start ID {target_marker_id}..."

                elif current_state == STATE_FOLLOW_LINE:
                    # 離開起點 2.0 秒後，若再次看到同賽道終點 ArUco 並對齊，則降落結束
                    if found_target and (time.time() - follow_start_time) > 2.0:
                        z_err = dist - TARGET_ARUCO_DIST_CM
                        lr_speed = x_pid.update(x_err)
                        up_speed = y_pid.update(y_err)
                        fwd_speed = z_pid.update(z_err)
                        yaw_speed = yaw_pid.update(yaw_deg)

                        in_range = (abs(x_err) <= 14.0) and (abs(y_err) <= 14.0) and (abs(z_err) <= 20.0)
                        aligned_counter = aligned_counter + 1 if in_range else max(0, aligned_counter - 1)
                        status_text = f"S1 End ID {target_marker_id} Align ({aligned_counter}/10)"

                        if is_flying and aligned_counter >= 10:
                            aligned_counter = 0
                            current_state = STATE_LANDING
                            print(f"[STATE] End ID {target_marker_id} reached -> Landing")
                            threading.Thread(target=async_land, args=(drone,), daemon=True).start()
                    else:
                        aligned_counter = max(0, aligned_counter - 1)
                        lr_speed, fwd_speed, up_speed, yaw_speed, last_dir = decide_wall_line_rc(
                            grid_active, grid_ratios, last_dir
                        )
                        status_text = f"S1 Wall 3x3 Follow (ID {target_marker_id})"

                elif current_state == STATE_LANDING:
                    status_text = "S2 Landed / Track Complete"

            cv2.putText(
                display_frame,
                f"Track:{TRACK_TYPE}(ID:{target_marker_id}) | State:{current_state} | Man:{is_executing_maneuver}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 200, 0),
                2,
            )
            cv2.putText(
                display_frame,
                status_text,
                (20, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                display_frame,
                f"RC: [LR:{lr_speed}, FB:{fwd_speed}, UD:{up_speed}, YAW:{-yaw_speed}]",
                (20, 94),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

            cv2.imshow("Lab10 Wall 3x3 + Manual Tello", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key != 255 and key != -1:
                if key == 27:
                    threading.Thread(target=async_land, args=(drone,), daemon=True).start()
                    time.sleep(1)
                    break
                keyboard(drone, key)
            else:
                if (
                    is_flying
                    and not is_executing_maneuver
                    and not is_manual_now
                    and current_state < STATE_LANDING
                ):
                    drone.send_rc_control(lr_speed, fwd_speed, up_speed, -yaw_speed)

    except KeyboardInterrupt:
        drone.land()
    finally:
        drone.send_rc_control(0, 0, 0, 0)
        drone.streamoff()
        cv2.destroyAllWindows()

    try:
        print(f"[SYSTEM] Remaining Battery: {drone.get_battery()}%")
    except Exception as e:
        print(f"[SYSTEM] Could not read battery: {e}")


if __name__ == "__main__":
    main()