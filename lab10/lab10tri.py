"""Lab10 三角形賽道：ArUco ID 4，右上 -> 向下 -> 向左回到起點。

沿用 lab10.py 的 stage 0..4 與 midterm/m1.py 手動按鍵：
1 起飛、2 降落、3 懸停、r 重置、b 上一 stage、n 下一 stage；
w/s 前後、a/d 左右、x/z 升降、c/v 偏航、5 高度、6 電量、ESC 降落退出。
按 t 為原版地面決策預覽；起飛與手動鍵仍直接控制實機，地面觀察時勿按 1。

在本檔所在資料夾執行：python lab10tri.py
0 找起點 ID 4；1 對齊；2 依 UP_RIGHT/DOWN/LEFT 循線；3 終點對齊；4 降落完成。
起點在左下頂點，沿斜邊右上到頂點，再向下，最後沿底邊向左回到 ID 4。
必須先離開起點視野，並完成 UP_RIGHT->DOWN->LEFT 兩次轉向才接受終點。
斜邊方向由影像線段估計，不強制左右/升降 RC 相同；ROUTE_VECTORS 只提供方向提示。
沿牆面循線：先修正垂直於目前線段的偏差，轉角減速、停等新影格確認。
可見轉角小幅超過時限時低速回正；換邊後先沿新線法向置中，再前進。
自動流程預設 FB=0，離牆距離先以原本 w/s 手動調整；不使用 IMU 速度猜後退量。
起點對齊後，先朝右上實際可見的斜邊進入，不把同時可見的底邊當成行進目標。
本版沒有執行測試或實飛驗證，門檻與速度由現場調整。
"""

import cv2
import cv2.aruco as aruco
import numpy as np
import time
import math
import logging
import threading
from pathlib import Path
from djitellopy import Tello

logging.getLogger("djitellopy").setLevel(logging.WARNING)

# ==========================================
# 三角形賽道參數微調區 (ArUco ID 4)
# ==========================================
ARUCO_ID = 4                 # 三角形起點／終點 ArUco ID
ROUTE_DIRECTIONS = ("UP_RIGHT", "DOWN", "LEFT")
ROUTE_VECTORS = {            # 影像方向：右為 +x、下為 +y；僅用來選線與避免反走
    "UP_RIGHT": (1.0, -0.65), # 依示意圖提供斜率提示；實際行進角度仍由影像估計
    "DOWN": (0.0, 1.0),
    "LEFT": (-1.0, 0.0),
}
LINE_ANGLE_TOLERANCE = 35.0   # 與方向提示允許的角度差 (度)，斜邊過陡/過平可調提示向量
HOUGH_MIN_LENGTH_RATIO = 0.16 # 線段至少跨 ROI 短邊的此比例
LINE_BAND_HALF_WIDTH = 14    # 蒐集線身像素做中心線擬合的半寬 (px)
CORNER_LINK_TOLERANCE = 22   # 兩條線交點附近須真的有膠帶 (px)
START_ABSENT_TIME = 0.8      # 同 ID 起終點：起點先離開視野此秒數才啟用終點
MARKER_LENGTH = 15.0         # ArUco 實際邊長 (cm)
WALL_TARGET_DIST = 95.0      # 起飛/降落對準牆上 ArUco 的目標距離 (cm)
AUTO_DEPTH_CONTROL = False  # 預設自動不前進/後退；距離由 w/s 手動調整
START_LINE_SPEED = 10        # 起點進入可見右上斜邊的 RC 向量大小
START_LOOKAHEAD_RATIO = 0.035 # 起步目標至少位於斜邊前方此畫面短邊距離

BLACK_THRESH = 63            # 現場實測二值化門檻
MORPH_KERNEL = 7             # 現場實測侵蝕/膨脹核大小

LINE_SPEED = 15              # 沿線 RC 向量大小；斜邊同時有左右與升降分量
CENTER_KP = 0.18             # 垂直於目前線段方向的置中增益，包含第一段右上斜邊
CENTER_MAX = 15              # 質心置中修正的最大速度上限
LINE_SLOW_SPEED = 7          # 偏線或接近轉角時，降低原方向推進速度 (RC)
CENTER_STOP_RATIO = 0.07     # 偏離畫面中心超過寬/高 7%：停止推進，只做橫向置中
CENTER_SLOW_RATIO = 0.025    # 偏離 2.5% 以上：以慢速推進
CENTER_DEADBAND_RATIO = 0.01 # 置中死區，避免小幅像素雜訊造成持續修正
TURN_SLOW_RATIO = 0.30       # 三角形銳角提早減速，距離剩處理畫面短邊 30% 即放慢
TURN_CAPTURE_RATIO = 0.035  # 轉角進入中心附近 3.5% 才停下確認並轉向
CORNER_APPROACH_SPEED = 6    # 轉角接近速度逐步降到 RC 3..6
CORNER_RECOVER_MAX = 6       # 沿實測線軸小幅反向回正的 RC 向量上限
CORNER_RECOVER_KP = 0.12
CORNER_RECOVER_LIMIT_RATIO = 0.12 # 超過畫面短邊 12% 時不自動回走
CORNER_RECOVER_TIMEOUT = 2.0
TURN_ALIGN_TIMEOUT = 3.0     # 換邊後置中新線的等待上限
TURN_ALIGN_CONFIRM_FRAMES = 3
LINE_REFERENCE_MAX_SHIFT_RATIO = 0.12 # 新線不可突然跳到另一條相距太遠的平行線
YAW_HOLD_KP = 1.5            # State 2 維持機身平行牆面的航向鎖定增益
CELL_FILL_THRESH = 0.08      # 九宮格單格黑線像素佔比門檻

MIN_LEAVE_TIME = 10.0        # 範例起點，需依三角形整圈實測時間調整
MIN_SEGMENT_TIME = 0.8       # 轉向後的防連跳時間；轉角到中心時會停下等待
TURN_CONFIRM_FRAMES = 5      # 轉角條件需連續成立幾幀才真正轉向

DEBUG_LOG_INTERVAL = 0.35    # 終端機定期印出遙測數據的間隔 (秒)

# ==========================================
# 全域狀態變數
# ==========================================
is_flying = False
is_busy_cmd = False
dry_run = False              # 按 [t] 切換地面模擬模式 (不轉馬達測試狀態機)
current_state = 0
move_dir = ROUTE_DIRECTIONS[0]
track_start_time = 0.0
segment_start_time = 0.0
turn_counter = 0
completed_turns = 0          # UP_RIGHT->DOWN->LEFT：兩次轉向後沿底邊回到起點
start_marker_left = False
marker_absent_since = None
segment_axis = None          # 目前線段實測方向；換邊時使用下一段量到的方向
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
    global is_flying, is_busy_cmd, current_state, move_dir, turn_counter, completed_turns, start_marker_left, marker_absent_since, segment_axis
    if is_busy_cmd or is_flying:
        print(f"[WARN] 忽略起飛指令 (is_busy_cmd={is_busy_cmd}, is_flying={is_flying})")
        return
    is_busy_cmd = True
    try:
        current_state = 0
        move_dir = ROUTE_DIRECTIONS[0]
        turn_counter = 0
        completed_turns = 0
        start_marker_left = False
        marker_absent_since = None
        segment_axis = None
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


def switch_direction(new_dir, active_names, seg_elapsed, measured_axis=None):
    global move_dir, segment_start_time, turn_counter, completed_turns, start_marker_left, marker_absent_since, segment_axis
    print(f"\n[TURN >>>] {move_dir} -> {new_dir} | 本段耗時:{seg_elapsed:.2f}s | 觸發格子:{active_names}\n")
    move_dir = new_dir
    segment_axis = direction_vector(new_dir) if measured_axis is None else measured_axis.copy()
    completed_turns += 1
    segment_start_time = time.time()
    turn_counter = 0


def keyboard(drone, key):
    global is_flying, dry_run, current_state, move_dir, track_start_time, segment_start_time, turn_counter, wall_yaw, completed_turns, start_marker_left, marker_absent_since, segment_axis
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
        move_dir = ROUTE_DIRECTIONS[0]
        turn_counter = 0
        completed_turns = 0
        start_marker_left = False
        marker_absent_since = None
        segment_axis = None
        print(f"\n[TEST] 地面模擬模式 (Dry-Run): {'開啟' if dry_run else '關閉'}\n")
    elif key == ord("r"):
        current_state = 0
        move_dir = ROUTE_DIRECTIONS[0]
        turn_counter = 0
        completed_turns = 0
        start_marker_left = False
        marker_absent_since = None
        segment_axis = None
        print(f"[INFO] State reset to 0, Dir reset to {move_dir}")
    elif key == ord("n"):
        current_state += 1
        if current_state == 2:
            now = time.time()
            track_start_time = now
            segment_start_time = now
            move_dir = ROUTE_DIRECTIONS[0]
            turn_counter = 0
            completed_turns = 0
            start_marker_left = False
            marker_absent_since = None
            segment_axis = None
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


def direction_vector(name):
    vector = np.asarray(ROUTE_VECTORS[name], dtype=np.float64)
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


def next_direction(name):
    index = ROUTE_DIRECTIONS.index(name)
    return ROUTE_DIRECTIONS[(index + 1) % len(ROUTE_DIRECTIONS)]


def fit_directional_line(points, segments, hint, image_center, reference=None, reference_point=None):
    """?????? Hough ???????????????????

    ?????????????????????????
    ?????????????????????????????????
    """
    expected = hint if reference is None else reference
    tolerance = 20.0 if reference is None else 15.0
    # ???? reference ????????????????
    if isinstance(reference, tuple):
        expected = np.asarray(reference, dtype=np.float64)
        tolerance = LINE_ANGLE_TOLERANCE
    expected = expected / max(float(np.linalg.norm(expected)), 1e-9)
    best = None
    for endpoints in segments:
        p, q = endpoints[:2], endpoints[2:]
        vector = q - p
        length = float(np.linalg.norm(vector))
        if length < 1:
            continue
        axis = vector / length
        if float(axis @ hint) < 0:
            axis = -axis
        # 起始斜邊必須真的朝右上，水平底邊不能因角度容許範圍而混入。
        if hint[0] > 0.1 and hint[1] < -0.1:
            if axis[0] <= 0 or axis[1] >= -math.sin(math.radians(8)):
                continue
        angle = math.degrees(math.acos(float(np.clip(axis @ expected, -1, 1))))
        if angle > tolerance:
            continue
        normal = np.array([-axis[1], axis[0]])
        error = float((p - image_center) @ normal)
        a, b = sorted((float((p - image_center) @ axis), float((q - image_center) @ axis)))
        # ????????????????????????????????
        if not isinstance(reference, tuple):
            behind_limit = (CORNER_RECOVER_LIMIT_RATIO * float(np.min(image_center * 2))
                            if reference is not None else 25)
            if b < -behind_limit:
                continue
        gap = max(0.0, a, -b)
        reference_error = abs(error)
        if reference_point is not None:
            reference_error = abs(float((p - reference_point) @ normal))
            if reference_error > float(np.min(image_center * 2)) * LINE_REFERENCE_MAX_SHIFT_RATIO:
                continue
        score = reference_error + angle * 1.5 + gap * 0.08 - min(length, 250) * 0.015
        if best is None or score < best[0]:
            best = (score, p.copy(), axis, a, b)
    if best is None:
        return None
    _, point, axis, segment_start, segment_end = best
    normal = np.array([-axis[1], axis[0]])
    distances = (points - point) @ normal
    projection = (points - image_center) @ axis
    # 修正中心線時只用所選 Hough 線段附近的像素，減少起點底邊交會處的干擾。
    near = points[(np.abs(distances) <= LINE_BAND_HALF_WIDTH) &
                  (projection >= segment_start - 10) & (projection <= segment_end + 10)]
    if len(near) < 30:
        return None
    # ???? Hough ?????????????????
    point = point + normal * float(np.median((near - point) @ normal))
    distances = (points - point) @ normal
    near = points[np.abs(distances) <= LINE_BAND_HALF_WIDTH]
    along = (near - point) @ axis
    return {"point": point, "axis": axis, "normal": normal, "pixels": near,
            "end": float(np.percentile(along, 99)),
            "error": float((point - image_center) @ normal)}


def analyze_track_geometry(mask, direction, display_frame, reference_point=None):
    """????????????????????? 45 ???????"""
    global segment_axis
    h, w = mask.shape
    mx, my = int(w * 0.125), int(h * 0.125)
    roi = mask[my:h - my, mx:w - mx]
    rh, rw = roi.shape
    minimum_length = max(30, int(min(rw, rh) * HOUGH_MIN_LENGTH_RATIO))
    detected = cv2.HoughLinesP(roi, 1, np.pi / 180, threshold=25,
                               minLineLength=minimum_length, maxLineGap=14)
    if detected is None:
        return None
    yy, xx = np.nonzero(roi)
    if len(xx) < 60:
        return None
    origin = np.array([mx, my], dtype=np.float64)
    points = np.column_stack((xx, yy)).astype(np.float64) + origin
    segments = detected.reshape(-1, 4).astype(np.float64)
    segments += np.array([mx, my, mx, my])
    image_center = np.array([w / 2, h / 2], dtype=np.float64)
    current = fit_directional_line(points, segments, direction_vector(direction),
                                   image_center, segment_axis, reference_point)
    if current is None:
        return None
    # ??????????????????????????????
    if segment_axis is None:
        segment_axis = current["axis"].copy()
    else:
        blended = segment_axis * 0.8 + current["axis"] * 0.2
        segment_axis = blended / max(float(np.linalg.norm(blended)), 1e-9)
    wanted = next_direction(direction)
    hint = direction_vector(wanted)
    following = fit_directional_line(points, segments, hint, image_center, tuple(hint))
    corner, distance, following_axis = None, None, None
    if following is not None:
        u, v = current["axis"], following["axis"]
        matrix = np.column_stack((u, -v))
        # ??????? 135 ????????????????????
        if abs(float(np.linalg.det(matrix))) >= math.sin(math.radians(12)):
            parameters = np.linalg.solve(matrix, following["point"] - current["point"])
            candidate = current["point"] + parameters[0] * u
            inside = mx <= candidate[0] < w - mx and my <= candidate[1] < h - my
            endpoint_matches = abs(float(parameters[0]) - current["end"]) <= max(28, min(h, w) * 0.045)
            # ???????????????????????????
            forward_support = (following["pixels"] - candidate) @ v
            supports_next = (np.count_nonzero(forward_support > 12) >= 35 and
                             float(np.max(forward_support)) >= min(rh, rw) * 0.10)
            x, y = np.rint(candidate).astype(int)
            radius = CORNER_LINK_TOLERANCE
            neighborhood = mask[max(0, y - radius):min(h, y + radius + 1),
                                max(0, x - radius):min(w, x + radius + 1)]
            linked = neighborhood.size > 0 and cv2.countNonZero(neighborhood) >= 25
            if inside and endpoint_matches and supports_next and linked:
                corner = candidate
                distance = float((corner - image_center) @ u)
                following_axis = v.copy()
    anchor = image_center + current["normal"] * current["error"]
    start = np.rint(anchor - current["axis"] * min(h, w) * 0.30).astype(int)
    end = np.rint(anchor + current["axis"] * min(h, w) * 0.30).astype(int)
    cv2.arrowedLine(display_frame, tuple(start), tuple(end), (0, 255, 255), 2, tipLength=0.08)
    cv2.circle(display_frame, tuple(np.rint(anchor).astype(int)), 5, (0, 200, 255), -1)
    if corner is not None:
        cv2.circle(display_frame, tuple(np.rint(corner).astype(int)), 9, (255, 0, 255), 2)
    return {"error": current["error"], "axis": current["axis"],
            "normal": current["normal"], "cross_scale": min(h, w),
            "along_scale": min(h, w), "corner_distance": distance,
            "next_axis": following_axis, "corner_point": corner, "anchor": anchor,
            "pixels": current["pixels"], "image_center": image_center,
            "front_extent": float((current["point"] - image_center) @ current["axis"]) + current["end"]}


def plan_start_entry(geometry):
    """只朝目前斜邊上實際可見、位於鏡頭右上方的點進入，不做盲飛。"""
    if geometry is None:
        return None
    delta = geometry["pixels"] - geometry["image_center"]
    forward = delta @ geometry["axis"]
    minimum = max(12, geometry["along_scale"] * START_LOOKAHEAD_RATIO)
    valid = ((forward >= minimum) & (delta[:, 0] > 6) & (delta[:, 1] < -6))
    if not np.any(valid):
        return None
    targets = delta[valid]
    target = targets[np.argmin(np.sum(targets * targets, axis=1))]
    velocity = target / max(float(np.linalg.norm(target)), 1e-9) * START_LINE_SPEED
    return int(round(velocity[0])), int(round(-velocity[1]))


def plan_line_motion(geometry, direction, now=None, recovery=None):
    """沿實測線軸前進；偏線法向置中，可見轉角小幅超過時限時回正。"""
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
    correction = (0.0 if normalized_error <= CENTER_DEADBAND_RATIO
                  else float(np.clip(error * CENTER_KP, -CENTER_MAX, CENTER_MAX)))
    speed, phase = LINE_SPEED, "FOLLOW"
    if normalized_error > CENTER_STOP_RATIO:
        speed, phase = 0, "RECENTER"
    elif normalized_error > CENTER_SLOW_RATIO:
        speed, phase = LINE_SLOW_SPEED, "CENTER SLOW"
    distance = geometry["corner_distance"]
    capture = TURN_CAPTURE_RATIO * geometry["along_scale"]
    recover_target = CENTER_DEADBAND_RATIO * geometry["along_scale"]
    ready = False
    if distance is not None:
        if distance < -CORNER_RECOVER_LIMIT_RATIO * geometry["along_scale"]:
            recovery["blocked"] = True
            return 0, 0, "CORNER TOO FAR - HOVER", False
        recovering = distance < -capture or (started is not None and distance < -recover_target)
        if recovering:
            if started is None:
                recovery["started_at"] = now
            speed = -max(3, min(CORNER_RECOVER_MAX, round(-distance * CORNER_RECOVER_KP)))
            phase = "CORNER RECOVER"
        else:
            recovery.pop("started_at", None)
        if not recovering and distance <= TURN_SLOW_RATIO * geometry["along_scale"]:
            span = max(1.0, TURN_SLOW_RATIO * geometry["along_scale"] - capture)
            remaining = max(0.0, distance - capture)
            approach = max(3, round(CORNER_APPROACH_SPEED * min(1.0, remaining / span)))
            speed = min(speed, approach)
            if phase == "FOLLOW":
                phase = "CORNER SLOW"
        if not recovering and abs(distance) <= capture:
            speed = 0
            ready = normalized_error <= CENTER_SLOW_RATIO
            phase = "CORNER CONFIRM" if ready else "CORNER RECENTER"
    elif started is not None:
        return 0, 0, "RECOVER CORNER LOST - HOVER", False
    elif geometry["front_extent"] < -capture:
        # 放寬候選線位置是為了回正；沒有可見轉角時仍不能只靠來時路前進。
        return 0, 0, "ONLY RETURN LINE - HOVER", False
    image_velocity = geometry["axis"] * speed + geometry["normal"] * correction
    # ?????? RC LR ????????? RC UD ???
    lr = int(np.clip(round(image_velocity[0]), -25, 25))
    ud = int(np.clip(round(-image_velocity[1]), -25, 25))
    return lr, ud, phase, ready


def main():
    global current_state, move_dir, track_start_time, segment_start_time, turn_counter, wall_yaw, completed_turns, start_marker_left, marker_absent_since, segment_axis

    calibration_path = Path(__file__).resolve().with_name("calibration_result.xml")
    fs = cv2.FileStorage(str(calibration_path), cv2.FILE_STORAGE_READ)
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
    start_entry_epoch = None
    start_entry_done = False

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
            # State 0 & 1: 尋找並對準牆上 ArUco ID 4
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
                    fwd_speed = z_pid.update(z_err) if AUTO_DEPTH_CONTROL else 0
                    yaw_speed = -yaw_pid.update(yaw_diff)

                    ok_z = (not AUTO_DEPTH_CONTROL) or abs(z_err) <= 15.0
                    ok_x = abs(x_err) <= 15.0
                    ok_y = abs(y_err) <= 15.0
                    ok_yaw = abs(yaw_diff) <= 15.0
                    is_aligned = ok_z and ok_x and ok_y and ok_yaw

                    target_reached_counter = target_reached_counter + 1 if is_aligned else max(0, target_reached_counter - 1)
                    status_text = f"S1[Align] Z:{dist:.0f} X:{x_err:.0f} Y:{y_err:.0f} Yaw:{yaw_diff:.0f} ({target_reached_counter}/8)"
                    debug_detail = (
                        f"ID4 Found | Dist:{dist:.1f}(err:{z_err:+.1f},{'OK' if ok_z else 'NG'}) "
                        f"X:{x_err:+.1f}({'OK' if ok_x else 'NG'}) Y:{y_err:+.1f}({'OK' if ok_y else 'NG'}) "
                        f"YawDiff:{yaw_diff:+.1f}({'OK' if ok_yaw else 'NG'}) Cnt:{target_reached_counter}/8"
                    )

                    if (is_flying or dry_run) and target_reached_counter >= 8:
                        target_reached_counter = 0
                        turn_counter = 0
                        completed_turns = 0
                        start_marker_left = False
                        marker_absent_since = None
                        segment_axis = None
                        x_pid.reset(); y_pid.reset(); z_pid.reset(); yaw_pid.reset()
                        move_dir = ROUTE_DIRECTIONS[0]
                        wall_yaw = curr_yaw
                        track_start_time = now
                        segment_start_time = now
                        current_state = 2
                        print(f"\n[STATE 1 -> 2] ArUco ID {ARUCO_ID} 對齊完成！鎖定基準 wall_yaw={wall_yaw}°, 開始往 {move_dir} 追線\n")
                else:
                    detected_list = ids.flatten().tolist() if ids is not None else []
                    status_text = f"S{current_state}: Searching ArUco ID {ARUCO_ID}..."
                    debug_detail = f"Searching ID {ARUCO_ID} (目前畫面看到 IDs: {detected_list})"

            # ==========================================================
            # State 2: 右上斜邊 -> 向下直邊 -> 向左底邊，轉角置中後換向
            # 九宮格索引: 0:TL, 1:TC, 2:TR | 3:ML, 4:MC, 5:MR | 6:BL, 7:BC, 8:BR
            # ==========================================================
            elif current_state == 2:
                elapsed = now - track_start_time
                seg_elapsed = now - segment_start_time
                control_key = (track_start_time, move_dir, completed_turns)
                if start_entry_epoch != track_start_time:
                    start_entry_epoch = track_start_time
                    start_entry_done = False
                if completed_turns > 0:
                    start_entry_done = True
                if control_key != recovery_key:
                    corner_recovery.clear()
                    recovery_key = control_key
                if turn_handoff is not None and (
                        turn_handoff["direction"] != move_dir or
                        turn_handoff["track_start"] != track_start_time):
                    turn_handoff = None

                # 三角形以影像交點判斷轉角，只保留防止連續誤切換的最短時間。
                min_seg_req = MIN_SEGMENT_TIME
                can_turn = seg_elapsed >= min_seg_req

                found_end, _, _, _, _, _, _ = get_marker_pose(
                    corners, ids, ARUCO_ID, MARKER_LENGTH, intrinsic, distortion
                )
                if not found_end:
                    if marker_absent_since is None:
                        marker_absent_since = now
                    if now - marker_absent_since >= START_ABSENT_TIME:
                        start_marker_left = True
                else:
                    marker_absent_since = None
                # 圖示的 ID 4 位於左下頂點：完成前兩彎，沿 LEFT 底邊接近起點才收尾。
                finish_leg = move_dir == "LEFT" and completed_turns >= 2
                if found_end:
                    if elapsed > MIN_LEAVE_TIME and start_marker_left and finish_leg:
                        print(f"\n[STATE 2 -> 3] 偵測到終點 ArUco ID {ARUCO_ID} (總飛行:{elapsed:.1f}s) -> 進入降落對齊\n")
                        target_reached_counter = 0
                        current_state = 3
                        continue
                    else:
                        if now - last_debug_print >= DEBUG_LOG_INTERVAL:
                            print(f"[INFO] 暫不接受終點 ID {ARUCO_ID}：時間 {elapsed:.1f}/{MIN_LEAVE_TIME}s，轉角 {completed_turns}/2，已離開起點={start_marker_left}")

                # 1. IMU 航向角鎖定
                yaw_hold_err = (wall_yaw - curr_yaw + 180) % 360 - 180
                yaw_speed = -int(max(-20, min(20, yaw_hold_err * YAW_HOLD_KP)))

                # 沿牆面只用 LR/UD，不能把 vgx 直接當作離牆速度而命令後退。
                fwd_speed = 0

                reference_point = turn_handoff["reference"] if turn_handoff is not None else None
                geometry = analyze_track_geometry(line_mask, move_dir, display_frame, reference_point)
                lr_speed, up_speed, line_phase, turn_cond = plan_line_motion(
                    geometry, move_dir, now, corner_recovery)
                if (not start_entry_done and move_dir == ROUTE_DIRECTIONS[0]
                        and turn_handoff is None and geometry is not None):
                    distance = geometry["corner_distance"]
                    near_first_corner = (distance is not None and
                                         distance <= TURN_SLOW_RATIO * geometry["along_scale"])
                    centered = abs(geometry["error"]) / geometry["cross_scale"] <= CENTER_SLOW_RATIO
                    if near_first_corner or (start_marker_left and centered):
                        start_entry_done = True
                    elif line_phase in ("FOLLOW", "CENTER SLOW", "RECENTER"):
                        entry = plan_start_entry(geometry)
                        if entry is not None:
                            lr_speed, up_speed = entry
                            turn_cond = False
                            line_phase = "START ENTER DIAGONAL"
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
                        # 只沿新線法向修正：適用斜邊、向下直邊與向左底邊。
                        error = geometry["error"]
                        ratio = abs(error) / geometry["cross_scale"]
                        correction = (0.0 if ratio <= CENTER_DEADBAND_RATIO else
                                      float(np.clip(error * CENTER_KP, -CENTER_MAX, CENTER_MAX)))
                        image_velocity = geometry["normal"] * correction
                        lr_speed = int(np.clip(round(image_velocity[0]), -25, 25))
                        up_speed = int(np.clip(round(-image_velocity[1]), -25, 25))
                        line_phase = "TURN ALIGN NEW EDGE"
                        if fresh_frame:
                            turn_handoff["reference"] = geometry["anchor"].copy()
                            turn_handoff["count"] = (turn_handoff["count"] + 1
                                                     if ratio <= CENTER_SLOW_RATIO else 0)
                        if turn_handoff["count"] >= TURN_ALIGN_CONFIRM_FRAMES:
                            turn_handoff = None
                            lr_speed, up_speed = 0, 0
                            line_phase = "NEW EDGE CENTERED - HOLD"
                next_dir = next_direction(move_dir)
                # 置中、轉角等待、失線時只處理牆面內的位置，不同時往牆面推進。
                if line_phase != "FOLLOW":
                    fwd_speed = 0
                # 確認必須來自新的相機影格，不能把同一張畫面重複算五次。
                if fresh_frame:
                    if can_turn and turn_cond:
                        turn_counter += 1
                        print(f"[TURN CHECK] 轉角已置中 ({move_dir}->{next_dir}) {turn_counter}/{TURN_CONFIRM_FRAMES} | 亮格:{active_names}")
                        if turn_counter >= TURN_CONFIRM_FRAMES:
                            turn_handoff = {
                                "direction": next_dir,
                                "reference": geometry["corner_point"].copy(),
                                "started_at": now, "track_start": track_start_time, "count": 0,
                            }
                            switch_direction(next_dir, active_names, seg_elapsed, geometry["next_axis"])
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
                    f"Phase:{line_phase} Cross:{cross_text}px Corner:{corner_text}px Turns:{completed_turns} StartLeft:{start_marker_left} | "
                    f"Grid:{active_names} | "
                    f"Yaw:{curr_yaw}°(Err:{yaw_hold_err:+d}°) vgx:{vx} H:{height_cm}cm"
                )

            # ==========================================================
            # State 3: 看到終點 ArUco ID 4，對準後垂直降落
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
                    fwd_speed = z_pid.update(z_err) if AUTO_DEPTH_CONTROL else 0
                    yaw_speed = -yaw_pid.update(yaw_diff)

                    is_centered = ((abs(x_err) <= 12.0) and (abs(y_err) <= 12.0)
                                   and ((not AUTO_DEPTH_CONTROL) or abs(z_err) <= 15.0)
                                   and (abs(yaw_diff) <= 15.0))
                    target_reached_counter = target_reached_counter + 1 if is_centered else max(0, target_reached_counter - 1)
                    status_text = f"S3[Align Land] X:{x_err:.0f} Y:{y_err:.0f} ({target_reached_counter}/10)"
                    debug_detail = f"End ID4 | Dist:{dist:.1f} X:{x_err:+.1f} Y:{y_err:+.1f} LandCnt:{target_reached_counter}/10"

                    if (is_flying or dry_run) and target_reached_counter >= 10:
                        current_state = 4
                        if dry_run:
                            print(f"\n[DRY-RUN] 到達終點 ID {ARUCO_ID}，模擬降落完成！\n")
                        else:
                            print(f"\n[STATE 3 -> 4] 到達終點 ID {ARUCO_ID}，執行降落！\n")
                            threading.Thread(target=async_land, args=(drone,), daemon=True).start()
                else:
                    # ??????? ID ????????????????
                    lr_speed, up_speed, fwd_speed, yaw_speed = 0, 0, 0, 0
                    status_text = f"S3: Lost End ID {ARUCO_ID} - HOVER"
                    debug_detail = f"S3 Lost ID {ARUCO_ID}, hover for re-acquisition"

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
