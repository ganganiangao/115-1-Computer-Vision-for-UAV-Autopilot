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
WALL_TARGET_DIST = 95.0      # 起飛/降落對準牆上 ArUco 的目標距離 (cm)

BLACK_THRESH = 63            # 現場實測二值化門檻
MORPH_KERNEL = 7             # 現場實測侵蝕/膨脹核大小

LINE_SPEED = 18              # 沿黑線巡航主速度 (建議 15~22)
CENTER_KP = 0.18             # 當前橫/直線相對畫面中心的位置修正增益
CENTER_MAX = 15              # 質心置中修正的最大速度上限
LINE_SLOW_SPEED = 7          # 偏線或接近轉角時，降低原方向推進速度 (RC)
CENTER_STOP_RATIO = 0.07     # 偏離畫面中心超過寬/高 7%：停止推進，只做橫向置中
CENTER_SLOW_RATIO = 0.025    # 偏離 2.5% 以上：以慢速推進
CENTER_DEADBAND_RATIO = 0.01 # 置中死區，避免小幅像素雜訊造成持續修正
TURN_SLOW_RATIO = 0.22       # 距離轉角剩畫面寬/高的 22% 時減速
TURN_CAPTURE_RATIO = 0.035  # 轉角進入中心附近 3.5% 才停下確認並轉向
LEFT_CORNER_SLOW_SPEED = 6   # 第三彎 LEFT->DOWN 提早放慢，保留前兩彎的巡航設定
LEFT_TURN_SLOW_RATIO = 0.32  # LEFT 段距轉角剩畫面寬 32% 即開始減速
CORNER_RECOVER_MAX = 6       # 仍看得到相連轉角時，允許小幅反向回正的 RC 上限
CORNER_RECOVER_KP = 0.12
CORNER_RECOVER_LIMIT_RATIO = 0.12 # 超過畫面寬/高 12% 不自動回走
CORNER_RECOVER_TIMEOUT = 2.0 # 回正超過此秒數仍未完成就懸停，需手動處理
TURN_ALIGN_TIMEOUT = 3.0     # 換邊後只置中新線，超時則懸停
TURN_ALIGN_CONFIRM_FRAMES = 3
LINE_PROFILE_MIN_FILL = 0.15 # 一條橫/直線至少橫跨 ROI 對應方向的 15%
TURN_BRANCH_MIN_RATIO = 0.10 # 下一段須在轉角之外延伸 ROI 的 10%，避免把線寬當分支
YAW_HOLD_KP = 1.5            # State 2 維持機身平行牆面的航向鎖定增益
CELL_FILL_THRESH = 0.08      # 九宮格單格黑線像素佔比門檻

MIN_LEAVE_TIME = 15.0        # 離開起點後，至少飛幾秒才允許再次偵測終點降落 (整圈約 22~26s)
MIN_SEGMENT_TIME = 1.8       # 每次轉向後，至少飛幾秒才允許偵測下一個轉角
TURN_CONFIRM_FRAMES = 5      # 轉角條件需連續成立幾幀才真正轉向

DEBUG_LOG_INTERVAL = 0.35    # 終端機定期印出遙測數據的間隔 (秒)

# ==========================================
# 全域狀態變數
# ==========================================
is_flying = False
is_busy_cmd = False
dry_run = False              # 按 [t] 切換地面模擬模式 (不轉馬達測試狀態機)
current_state = 0
move_dir = "RIGHT"
track_start_time = 0.0
segment_start_time = 0.0
up_segment_duration = 5.0    # 記錄 UP 段實際飛行秒數，作為 DOWN 段最低飛行時間參考
turn_counter = 0
completed_turns = 0          # RIGHT->UP->LEFT->DOWN->RIGHT 共四次後才接受終點
wall_yaw = 0                 # 在 State 1 對齊完成時記錄的正對牆面 IMU 角度

CELL_NAMES = ["TL", "TC", "TR", "ML", "MC", "MR", "BL", "BC", "BR"]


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
    global is_flying, is_busy_cmd, current_state, move_dir, turn_counter, completed_turns
    if is_busy_cmd or is_flying:
        print(f"[WARN] 忽略起飛指令 (is_busy_cmd={is_busy_cmd}, is_flying={is_flying})")
        return
    is_busy_cmd = True
    try:
        current_state = 0
        move_dir = "RIGHT"
        turn_counter = 0
        completed_turns = 0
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


def switch_direction(new_dir, active_names, seg_elapsed):
    global move_dir, segment_start_time, turn_counter, up_segment_duration, completed_turns
    if move_dir == "UP" and new_dir == "LEFT":
        up_segment_duration = seg_elapsed
        print(f"\n[TURN >>>] {move_dir} -> {new_dir} | 本段耗時:{seg_elapsed:.2f}s (記錄上升基準時間) | 觸發格子:{active_names}\n")
    else:
        print(f"\n[TURN >>>] {move_dir} -> {new_dir} | 本段耗時:{seg_elapsed:.2f}s | 觸發格子:{active_names}\n")
    move_dir = new_dir
    completed_turns += 1
    segment_start_time = time.time()
    turn_counter = 0


def keyboard(drone, key):
    global is_flying, dry_run, current_state, move_dir, track_start_time, segment_start_time, turn_counter, wall_yaw, completed_turns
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
        move_dir = "RIGHT"
        turn_counter = 0
        completed_turns = 0
        print(f"\n[TEST] 地面模擬模式 (Dry-Run): {'開啟' if dry_run else '關閉'}\n")
    elif key == ord("r"):
        current_state = 0
        move_dir = "RIGHT"
        turn_counter = 0
        completed_turns = 0
        print("[INFO] State reset to 0, Dir reset to RIGHT")
    elif key == ord("n"):
        current_state += 1
        if current_state == 2:
            now = time.time()
            track_start_time = now
            segment_start_time = now
            move_dir = "RIGHT"
            turn_counter = 0
            completed_turns = 0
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

    roi = mask[margin_y:margin_y + roi_h, margin_x:margin_x + roi_w]
    M = cv2.moments(roi)
    err_x, err_y = 0.0, 0.0
    if M["m00"] > 0:
        cx = int(M["m10"] / M["m00"]) + margin_x
        cy = int(M["m01"] / M["m00"]) + margin_y
        # 全 ROI 質心只作參考；State 2 使用黃色橫/直線的位置控制。
        cv2.circle(display_frame, (cx, cy), 5, (150, 150, 150), -1)
        err_x = cx - (w / 2.0)
        err_y = (h / 2.0) - cy

    return active, active_names, ratios, err_x, err_y


def profile_runs(profile, minimum):
    """找出投影量足夠的連續區間，避免把 L 形整體質心當成線的位置。"""
    indices = np.flatnonzero(profile >= minimum)
    if not len(indices):
        return []
    return np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)


def analyze_track_geometry(mask, direction, display_frame, reference_position=None):
    """量測目前橫線的高度／直線的左右位置，以及前端真正相連的轉角。

    九宮格仍作顯示；轉角不再要求固定的 TC/ML 等格子亮起。
    同一個連通線段中，只接受前端的預定分支，不選擇來時的線。
    """
    h, w = mask.shape
    mx, my = int(w * 0.125), int(h * 0.125)
    roi = mask[my:h - my, mx:w - mx]
    rh, rw = roi.shape
    horizontal = direction in ("RIGHT", "LEFT")
    axis_size = rh if horizontal else rw
    span_size = rw if horizontal else rh
    reference = h / 2 - my if horizontal else w / 2 - mx
    if reference_position is not None:
        # 換邊時以已確認的轉角位置找新線，不突然選到另一條平行邊。
        reference = reference_position - (my if horizontal else mx)
    profile = np.count_nonzero(roi, axis=1 if horizontal else 0)
    bands = [band for band in profile_runs(profile, max(8, span_size * LINE_PROFILE_MIN_FILL))
             if 2 <= len(band) <= axis_size * 0.18]
    if not bands:
        return None
    band = min(bands, key=lambda group: abs(float(np.mean(group)) - reference))
    if reference_position is not None and abs(float(np.mean(band)) - reference) > axis_size * 0.12:
        return None
    lo, hi = int(band[0]), int(band[-1]) + 1
    count, labels, stats, _ = cv2.connectedComponentsWithStats(roi, 8)
    band_labels = labels[lo:hi, :] if horizontal else labels[:, lo:hi]
    all_counts = np.bincount(band_labels.ravel(), minlength=count).astype(float)
    # 起點 ArUco 遮罩可能切開黑線；同一高度上優先選行進方向那一側。
    if horizontal:
        leading = band_labels[:, rw // 2:] if direction == "RIGHT" else band_labels[:, :rw // 2]
    else:
        leading = band_labels[:rh // 2, :] if direction == "UP" else band_labels[rh // 2:, :]
    scores = np.bincount(leading.ravel(), minlength=count) + all_counts * 0.1
    scores[0] = 0
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < 60 or all_counts[label] < 20:
            scores[label] = 0
    if float(np.max(scores)) <= 0:
        return None
    component = labels == int(np.argmax(scores))
    local_profile = np.count_nonzero(component, axis=1 if horizontal else 0)
    weights = local_profile[lo:hi].astype(float)
    if weights.sum() == 0:
        return None
    position = float(np.average(np.arange(lo, hi), weights=weights))
    gap = max(3, hi - lo)
    if horizontal:
        support = np.count_nonzero(component[lo:hi, :], axis=0)
        longitudinal = np.flatnonzero(support >= max(2, (hi - lo) * 0.3))
        if not len(longitudinal):
            return None
        endpoint = float(longitudinal[-1] if direction == "RIGHT" else longitudinal[0])
        branch_area = (component[:max(0, lo - gap), :] if direction == "RIGHT"
                       else component[min(rh, hi + gap):, :])
        branch_profile = np.count_nonzero(branch_area, axis=0)
        branch_runs = profile_runs(branch_profile, max(12, rh * TURN_BRANCH_MIN_RATIO))
        sign = 1 if direction == "RIGHT" else -1
        along_center = w / 2 - mx
        cross_error = h / 2 - (position + my)  # 畫面線在上方 -> 正值 -> 上升
        cross_scale, along_scale = h, w
    else:
        support = np.count_nonzero(component[:, lo:hi], axis=1)
        longitudinal = np.flatnonzero(support >= max(2, (hi - lo) * 0.3))
        if not len(longitudinal):
            return None
        endpoint = float(longitudinal[0] if direction == "UP" else longitudinal[-1])
        branch_area = (component[:, :max(0, lo - gap)] if direction == "UP"
                       else component[:, min(rw, hi + gap):])
        branch_profile = np.count_nonzero(branch_area, axis=1)
        branch_runs = profile_runs(branch_profile, max(12, rw * TURN_BRANCH_MIN_RATIO))
        sign = -1 if direction == "UP" else 1
        along_center = h / 2 - my
        cross_error = position + mx - w / 2  # 畫面線在右方 -> 正值 -> 右移
        cross_scale, along_scale = w, h
    corner = None
    endpoint_tolerance = max(12, (hi - lo) * 2)
    for group in branch_runs:
        if len(group) > span_size * 0.18:
            continue
        branch_position = float(np.average(group, weights=branch_profile[group]))
        if abs(branch_position - endpoint) <= endpoint_tolerance:
            if corner is None or sign * branch_position > sign * corner:
                corner = branch_position
    corner_distance = None if corner is None else sign * (corner - along_center)
    if horizontal:
        y = round(position + my)
        cv2.line(display_frame, (mx, y), (w - mx, y), (0, 255, 255), 2)
        if corner is not None:
            cv2.circle(display_frame, (round(corner + mx), y), 9, (255, 0, 255), 2)
    else:
        x = round(position + mx)
        cv2.line(display_frame, (x, my), (x, h - my), (0, 255, 255), 2)
        if corner is not None:
            cv2.circle(display_frame, (x, round(corner + my)), 9, (255, 0, 255), 2)
    line_position = position + (my if horizontal else mx)
    corner_point = None
    if corner is not None:
        corner_point = ((corner + mx, position + my) if horizontal
                        else (position + mx, corner + my))
    return {"error": cross_error, "cross_scale": cross_scale,
            "along_scale": along_scale, "corner_distance": corner_distance,
            "line_position": line_position, "corner_point": corner_point}


def plan_line_motion(geometry, direction, now=None, recovery=None):
    """偏線先置中；可見轉角小幅超過時低速回正，超出範圍或超時則停止。"""
    if now is None:
        now = time.time()
    if recovery is None:
        recovery = {}
    if recovery.get("blocked"):
        return 0, 0, "CORNER RECOVER BLOCKED - HOVER", False
    started = recovery.get("started_at")
    if started is not None and now - started >= CORNER_RECOVER_TIMEOUT:
        recovery["blocked"] = True
        return 0, 0, "CORNER RECOVER TIMEOUT - HOVER", False
    if geometry is None:
        return 0, 0, "LINE LOST - HOVER", False
    error = geometry["error"]
    normalized_error = abs(error) / geometry["cross_scale"]
    correction = (0 if normalized_error <= CENTER_DEADBAND_RATIO
                  else int(np.clip(error * CENTER_KP, -CENTER_MAX, CENTER_MAX)))
    speed, phase = LINE_SPEED, "FOLLOW"
    if normalized_error > CENTER_STOP_RATIO:
        speed, phase = 0, "RECENTER"
    elif normalized_error > CENTER_SLOW_RATIO:
        speed, phase = LINE_SLOW_SPEED, "CENTER SLOW"
    corner_distance = geometry["corner_distance"]
    capture = TURN_CAPTURE_RATIO * geometry["along_scale"]
    recover_target = CENTER_DEADBAND_RATIO * geometry["along_scale"]
    ready = False
    if corner_distance is not None:
        limit = CORNER_RECOVER_LIMIT_RATIO * geometry["along_scale"]
        if corner_distance < -limit:
            recovery["blocked"] = True
            return 0, 0, "CORNER TOO FAR - HOVER", False
        recovering = (corner_distance < -capture or
                      (started is not None and corner_distance < -recover_target))
        if recovering:
            if started is None:
                recovery["started_at"] = now
            # 方向狀態不改變，只沿目前線段小幅回正已確認且仍可見的轉角。
            # LEFT 段速度為負會映射成小幅右移，讓左上角回到中心。
            speed = -max(3, min(CORNER_RECOVER_MAX, round(-corner_distance * CORNER_RECOVER_KP)))
            phase = "CORNER RECOVER"
        else:
            recovery.pop("started_at", None)
        slow_ratio = LEFT_TURN_SLOW_RATIO if direction == "LEFT" else TURN_SLOW_RATIO
        slow_speed = LEFT_CORNER_SLOW_SPEED if direction == "LEFT" else LINE_SLOW_SPEED
        if not recovering and corner_distance <= slow_ratio * geometry["along_scale"]:
            if direction == "LEFT":
                remaining = max(0.0, corner_distance - capture)
                span = max(1.0, slow_ratio * geometry["along_scale"] - capture)
                approach = max(3, round(slow_speed * min(1.0, remaining / span)))
            else:
                approach = slow_speed
            speed = min(speed, approach)
            if phase == "FOLLOW":
                phase = "CORNER SLOW"
        if not recovering and abs(corner_distance) <= capture:
            speed = 0
            ready = normalized_error <= CENTER_SLOW_RATIO
            phase = "CORNER CONFIRM" if ready else "CORNER RECENTER"
    elif started is not None:
        # 不使用消失前的轉角座標盲目繼續回走。
        return 0, 0, "RECOVER CORNER LOST - HOVER", False
    if direction == "RIGHT":
        return speed, correction, phase, ready
    if direction == "LEFT":
        return -speed, correction, phase, ready
    if direction == "UP":
        return correction, speed, phase, ready
    return correction, -speed, phase, ready


def main():
    global current_state, move_dir, track_start_time, segment_start_time, turn_counter, wall_yaw, completed_turns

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
    previous_frame = None
    corner_recovery = {}
    recovery_key = None
    turn_handoff = None

    try:
        while True:
            now = time.time()
            frame = frame_read.frame
            if frame is None:
                cv2.waitKey(1)
                continue
            fresh_frame = frame is not previous_frame
            previous_frame = frame

            display_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)

            corners, ids, _ = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)
            if ids is not None:
                aruco.drawDetectedMarkers(display_frame, corners, ids)

            thresh_val = cv2.getTrackbarPos("BlackThresh", "Tuning")
            morph_size = cv2.getTrackbarPos("MorphKernel", "Tuning")
            line_mask = preprocess_wall_line(display_frame, corners, thresh_val, morph_size)
            active, active_names, ratios, line_err_x, line_err_y = analyze_nine_grid(line_mask, display_frame)

            curr_yaw = safe_get(drone.get_yaw, 0)
            vx = safe_get(drone.get_speed_x, 0)
            vy = safe_get(drone.get_speed_y, 0)
            height_cm = safe_get(drone.get_height, 0)

            lr_speed, fwd_speed, up_speed, yaw_speed = 0, 0, 0, 0
            status_text = "Waiting..."
            debug_detail = ""

            # ==========================================================
            # State 0 & 1: 尋找並對準牆上 ArUco ID 2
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

                    ok_z = abs(z_err) <= 15.0
                    ok_x = abs(x_err) <= 15.0
                    ok_y = abs(y_err) <= 15.0
                    ok_yaw = abs(yaw_diff) <= 15.0
                    is_aligned = ok_z and ok_x and ok_y and ok_yaw

                    target_reached_counter = target_reached_counter + 1 if is_aligned else max(0, target_reached_counter - 1)
                    status_text = f"S1[Align] Z:{dist:.0f} X:{x_err:.0f} Y:{y_err:.0f} Yaw:{yaw_diff:.0f} ({target_reached_counter}/8)"
                    debug_detail = (
                        f"ID2 Found | Dist:{dist:.1f}(err:{z_err:+.1f},{'OK' if ok_z else 'NG'}) "
                        f"X:{x_err:+.1f}({'OK' if ok_x else 'NG'}) Y:{y_err:+.1f}({'OK' if ok_y else 'NG'}) "
                        f"YawDiff:{yaw_diff:+.1f}({'OK' if ok_yaw else 'NG'}) Cnt:{target_reached_counter}/8"
                    )

                    if (is_flying or dry_run) and target_reached_counter >= 8:
                        target_reached_counter = 0
                        turn_counter = 0
                        completed_turns = 0
                        x_pid.reset(); y_pid.reset(); z_pid.reset(); yaw_pid.reset()
                        move_dir = "RIGHT"
                        wall_yaw = curr_yaw
                        track_start_time = now
                        segment_start_time = now
                        current_state = 2
                        print(f"\n[STATE 1 -> 2] ArUco ID {ARUCO_ID} 對齊完成！鎖定基準 wall_yaw={wall_yaw}°, 開始往 RIGHT 追線\n")
                else:
                    detected_list = ids.flatten().tolist() if ids is not None else []
                    status_text = f"S{current_state}: Searching ArUco ID {ARUCO_ID}..."
                    debug_detail = f"Searching ID {ARUCO_ID} (目前畫面看到 IDs: {detected_list})"

            # ==========================================================
            # State 2: 方向專用橫/直線置中 + 轉角停等確認 + IMU 航向鎖定
            # 九宮格索引: 0:TL, 1:TC, 2:TR | 3:ML, 4:MC, 5:MR | 6:BL, 7:BC, 8:BR
            # ==========================================================
            elif current_state == 2:
                elapsed = now - track_start_time
                seg_elapsed = now - segment_start_time
                key = (track_start_time, move_dir, completed_turns)
                if key != recovery_key:
                    corner_recovery.clear()
                    recovery_key = key
                if turn_handoff is not None and (
                        turn_handoff["direction"] != move_dir or
                        turn_handoff["track_start"] != track_start_time):
                    turn_handoff = None

                # DOWN 段需至少飛滿 UP 段時間的 65%，避免半空中提早右轉
                min_seg_req = max(MIN_SEGMENT_TIME, up_segment_duration * 0.65) if move_dir == "DOWN" else MIN_SEGMENT_TIME
                can_turn = seg_elapsed >= min_seg_req

                found_end, _, _, _, _, _, _ = get_marker_pose(
                    corners, ids, ARUCO_ID, MARKER_LENGTH, intrinsic, distortion
                )
                if found_end:
                    if elapsed > MIN_LEAVE_TIME and completed_turns >= 4:
                        print(f"\n[STATE 2 -> 3] 偵測到終點 ArUco ID {ARUCO_ID} (總飛行:{elapsed:.1f}s) -> 進入降落對齊\n")
                        target_reached_counter = 0
                        current_state = 3
                        continue
                    else:
                        if now - last_debug_print >= DEBUG_LOG_INTERVAL:
                            print(f"[INFO] 暫不接受終點 ID {ARUCO_ID}：時間 {elapsed:.1f}/{MIN_LEAVE_TIME}s，轉角 {completed_turns}/4")

                # 1. IMU 航向角鎖定
                yaw_hold_err = (wall_yaw - curr_yaw + 180) % 360 - 180
                yaw_speed = -int(max(-20, min(20, yaw_hold_err * YAW_HOLD_KP)))

                # 2. 前後速度阻尼
                if abs(vx) >= 1:
                    fwd_speed = int(max(-10, min(10, -vx * 5)))

                reference_position = turn_handoff["reference"] if turn_handoff is not None else None
                geometry = analyze_track_geometry(line_mask, move_dir, display_frame, reference_position)
                lr_speed, up_speed, line_phase, turn_cond = plan_line_motion(
                    geometry, move_dir, now, corner_recovery)
                if turn_handoff is not None:
                    turn_cond = False
                    if turn_handoff.get("expired"):
                        lr_speed, up_speed = 0, 0
                        line_phase = "TURN ALIGN TIMEOUT - HOVER"
                    elif now - turn_handoff["started_at"] >= TURN_ALIGN_TIMEOUT:
                        turn_handoff["expired"] = True
                        lr_speed, up_speed = 0, 0
                        line_phase = "TURN ALIGN TIMEOUT - HOVER"
                    elif geometry is None:
                        lr_speed, up_speed = 0, 0
                        line_phase = "NEW EDGE LOST - HOVER"
                        if fresh_frame:
                            turn_handoff["count"] = 0
                    else:
                        # 換向後先只修正新邊的橫向偏差；DOWN 段在此期間不下降。
                        error = geometry["error"]
                        ratio = abs(error) / geometry["cross_scale"]
                        correction = (0 if ratio <= CENTER_DEADBAND_RATIO else
                                      int(np.clip(error * CENTER_KP, -CENTER_MAX, CENTER_MAX)))
                        if move_dir in ("UP", "DOWN"):
                            lr_speed, up_speed = correction, 0
                        else:
                            lr_speed, up_speed = 0, correction
                        line_phase = "TURN ALIGN NEW EDGE"
                        if fresh_frame:
                            turn_handoff["reference"] = geometry["line_position"]
                            turn_handoff["count"] = (turn_handoff["count"] + 1
                                                     if ratio <= CENTER_SLOW_RATIO else 0)
                        if turn_handoff["count"] >= TURN_ALIGN_CONFIRM_FRAMES:
                            turn_handoff = None
                            lr_speed, up_speed = 0, 0
                            line_phase = "NEW EDGE CENTERED - HOLD"
                next_dir = {"RIGHT": "UP", "UP": "LEFT", "LEFT": "DOWN", "DOWN": "RIGHT"}[move_dir]
                # 置中、轉角等待、失線時只處理牆面內的位置，不同時往牆面推進。
                if line_phase != "FOLLOW":
                    fwd_speed = 0
                # 確認必須來自新的相機影格，不能把同一張畫面重複算五次。
                if fresh_frame:
                    if can_turn and turn_cond:
                        turn_counter += 1
                        print(f"[TURN CHECK] 轉角已置中 ({move_dir}->{next_dir}) {turn_counter}/{TURN_CONFIRM_FRAMES} | 亮格:{active_names}")
                        if turn_counter >= TURN_CONFIRM_FRAMES:
                            point = geometry["corner_point"]
                            turn_handoff = {
                                "direction": next_dir,
                                "reference": point[0] if next_dir in ("UP", "DOWN") else point[1],
                                "started_at": now, "track_start": track_start_time, "count": 0,
                            }
                            switch_direction(next_dir, active_names, seg_elapsed)
                            # 本幀立刻撤掉原方向命令；下一輪再按新方向置中。
                            lr_speed, up_speed, fwd_speed = 0, 0, 0
                            line_phase = "TURN SWITCH - HOLD"
                    else:
                        if turn_counter > 0:
                            print(f"[TURN RESET] 等待轉角重新置中 (can_turn={can_turn}, phase={line_phase})")
                        turn_counter = 0
                prev_turn_counter = turn_counter

                cross_error = geometry["error"] if geometry is not None else None
                corner_distance = geometry["corner_distance"] if geometry is not None else None
                cross_text = "NA" if cross_error is None else f"{cross_error:+.0f}"
                corner_text = "NA" if corner_distance is None else f"{corner_distance:+.0f}"
                status_text = f"S2[{move_dir}] {line_phase} | Cross:{cross_text}px Corner:{corner_text}px | Turn:{turn_counter}/{TURN_CONFIRM_FRAMES}"
                debug_detail = (
                    f"Dir:{move_dir} SegT:{seg_elapsed:.1f}/{min_seg_req:.1f}s({'可轉' if can_turn else '鎖定'}) | "
                    f"Phase:{line_phase} Cross:{cross_text}px Corner:{corner_text}px Turns:{completed_turns}/4 | "
                    f"Grid:{active_names} | "
                    f"Yaw:{curr_yaw}°(Err:{yaw_hold_err:+d}°) vgx:{vx} H:{height_cm}cm"
                )

            # ==========================================================
            # State 3: 看到終點 ArUco ID 2，對準後垂直降落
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

                    is_centered = (abs(x_err) <= 12.0) and (abs(y_err) <= 12.0)
                    target_reached_counter = target_reached_counter + 1 if is_centered else max(0, target_reached_counter - 1)
                    status_text = f"S3[Align Land] X:{x_err:.0f} Y:{y_err:.0f} ({target_reached_counter}/10)"
                    debug_detail = f"End ID2 | Dist:{dist:.1f} X:{x_err:+.1f} Y:{y_err:+.1f} LandCnt:{target_reached_counter}/10"

                    if (is_flying or dry_run) and target_reached_counter >= 10:
                        current_state = 4
                        if dry_run:
                            print(f"\n[DRY-RUN] 到達終點 ID {ARUCO_ID}，模擬降落完成！\n")
                        else:
                            print(f"\n[STATE 3 -> 4] 到達終點 ID {ARUCO_ID}，執行降落！\n")
                            threading.Thread(target=async_land, args=(drone,), daemon=True).start()
                else:
                    if move_dir == "RIGHT":
                        lr_speed = 12
                    elif move_dir == "LEFT":
                        lr_speed = -12
                    status_text = f"S3: Searching End ID {ARUCO_ID}..."
                    debug_detail = f"S3 Lost ID {ARUCO_ID}, sliding {move_dir} to re-acquire"

            elif current_state == 4:
                status_text = "S4: Landed. Track Complete!"
                debug_detail = "Mission Finished (State 4)"

            if now - last_debug_print >= DEBUG_LOG_INTERVAL:
                last_debug_print = now
                mode_str = "DRY" if dry_run else ("FLY" if is_flying else "IDL")
                print(f"[{mode_str}|S{current_state}] {debug_detail} => RC(LR:{lr_speed:+d}, FB:{fwd_speed:+d}, UD:{up_speed:+d}, YAW:{-yaw_speed:+d})")

            mode_tag = "DRY-RUN" if dry_run else ("FLYING" if is_flying else "IDLE")
            cv2.putText(display_frame, f"[{mode_tag}] State: {current_state} | Dir: {move_dir} | Active: {','.join(active_names)}",
                        (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 200, 0), 2)
            cv2.putText(display_frame, status_text,
                        (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
            cv2.putText(display_frame, f"RC:[LR:{lr_speed}, FB:{fwd_speed}, UD:{up_speed}, YAW:{-yaw_speed}] H:{height_cm}cm Yaw:{curr_yaw}",
                        (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)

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
