"""Lab10 三角形賽道：ArUco ID 4，右上 -> 向下 -> 向左回到起點。

沿用 lab10.py 的 stage 0..4 與 midterm/m1.py 手動按鍵：
1 起飛、2 降落、3 暫停懸停／繼續、r 重置、b 上一 stage、n 下一 stage；
w/s 前後、a/d 左右、x/z 升降、c/v 偏航、5 高度、6 電量、ESC 降落退出。
按 t 切換地面預覽。預覽時不允許起飛或手動移動，飛行中不能切換預覽。

在本檔所在資料夾執行：python lab10tri.py
0 找起點 ID 4；1 對齊；2 依 UP_RIGHT/DOWN/LEFT 循線；3 終點對齊；4 降落完成。
起點在左下頂點，沿斜邊右上到頂點，再向下，最後沿底邊向左回到 ID 4。
必須先離開起點視野，並完成 UP_RIGHT->DOWN->LEFT 兩次轉向才接受終點。
斜邊方向由影像線段估計，不強制左右/升降 RC 相同；ROUTE_VECTORS 只提供方向提示。
沿牆面循線：先修正垂直於目前線段的偏差，轉角減速、停等新影格確認。
可見轉角小幅超過時限時低速回正；換邊後先沿新線法向置中，再前進。
自動流程預設 FB=0，離牆距離先以原本 w/s 手動調整；不使用 IMU 速度猜後退量。
起點對齊後，先朝右上實際可見的斜邊進入，不把同時可見的底邊當成行進目標。
黃箭頭是偵測到的線軸；青色箭頭是送給 SDK 的 LR/UD（預覽時為橘色計畫值）。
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
LINE_ANGLE_TOLERANCE = 35.0   # 初次辨識斜邊時，與方向提示允許的角度差 (度)
HOUGH_MIN_LENGTH_RATIO = 0.16 # 線段至少跨 ROI 短邊的此比例
LINE_BAND_HALF_WIDTH = 14    # 蒐集線身像素做中心線擬合的半寬 (px)
CORNER_LINK_TOLERANCE = 22   # 兩條線交點附近須真的有膠帶 (px)
START_ABSENT_TIME = 0.8      # 同 ID 起終點：起點先離開視野此秒數才啟用終點
MARKER_LENGTH = 15.0         # ArUco 實際邊長 (cm)
WALL_TARGET_DIST = 95.0      # 起飛/降落對準牆上 ArUco 的目標距離 (cm)
MARKER_XY_TOLERANCE = 8.0    # 起終點允許的左右、上下誤差 (cm)
MARKER_YAW_TOLERANCE = 10.0  # 減少斜對牆面時，橫移造成的離牆漂移 (度)
AUTO_DEPTH_CONTROL = False  # 預設自動不前進/後退；距離由 w/s 手動調整
START_LINE_SPEED = 18        # 起步 RC 向量大小，和循線巡航同級
START_LOOKAHEAD_RATIO = 0.25 # 沿擬合中心線前視，距離受實際可見線段限制
DIAGONAL_MIN_RC = 6          # 正常右上行進時保留雙軸分量，靠近轉角時允許減速

BLACK_THRESH = 63            # 現場實測二值化門檻
MORPH_KERNEL = 7             # 現場實測侵蝕/膨脹核大小

LINE_SPEED = 18              # 沿線 RC 向量大小；斜邊同時有左右與升降分量
CENTER_KP = 0.18             # 垂直於目前線段方向的置中增益，包含第一段右上斜邊
CENTER_MAX = 15              # 質心置中修正的最大速度上限
LINE_SLOW_SPEED = 7          # 偏線或接近轉角時，降低原方向推進速度 (RC)
CENTER_STOP_RATIO = 0.07     # 偏離畫面中心超過寬/高 7%：停止推進，只做橫向置中
CENTER_SLOW_RATIO = 0.025    # 偏離 2.5% 以上：以慢速推進
CENTER_DEADBAND_RATIO = 0.01 # 置中死區，避免小幅像素雜訊造成持續修正
TURN_SLOW_RATIO = 0.30       # 三角形銳角提早減速，距離剩處理畫面短邊 30% 即放慢
TURN_CAPTURE_RATIO = 0.035  # 轉角進入中心附近 3.5% 才停下確認並轉向
CORNER_APPROACH_SPEED = 9    # 轉角接近速度逐步降到 RC 5..9
CORNER_RECOVER_MAX = 6       # 沿實測線軸小幅反向回正的 RC 向量上限
CORNER_RECOVER_KP = 0.12
CORNER_RECOVER_LIMIT_RATIO = 0.12 # 超過畫面短邊 12% 時不自動回走
CORNER_RECOVER_TIMEOUT = 2.0
TURN_ALIGN_TIMEOUT = 3.0     # 換邊後置中新線的等待上限
TURN_ALIGN_CONFIRM_FRAMES = 3
LINE_REFERENCE_MAX_SHIFT_RATIO = 0.12 # 新線不可突然跳到另一條相距太遠的平行線
YAW_HOLD_KP = 1.5            # State 2 維持機身平行牆面的航向鎖定增益
CELL_FILL_THRESH = 0.08      # 九宮格單格黑線像素佔比門檻

MIN_SEGMENT_TIME = 0.8       # 轉向後的防連跳時間；轉角到中心時會停下等待
TURN_CONFIRM_FRAMES = 5      # 轉角條件需連續成立幾幀才真正轉向
FRAME_TIMEOUT = 0.4          # 影像停更時停止送出舊移動指令，改送懸停

DEBUG_LOG_INTERVAL = 0.35    # 終端機定期印出遙測數據的間隔 (秒)

# ==========================================
# 全域狀態變數
# ==========================================
is_flying = False
is_busy_cmd = False
dry_run = False              # 按 [t] 切換地面模擬模式 (不轉馬達測試狀態機)
paused = False
flight_thread = None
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
        self.reset()

    def reset(self): # 清除之前控制紀錄
        self.prev_error = None
        self.integral = 0.0
        self.prev_time = time.time()

    def update(self, error, custom_max=None):
        current_time = time.time()
        dt = max(0.001, current_time - self.prev_time)
        self.integral = max(-50.0, min(50.0, self.integral + error * dt)) #I
        derivative = 0.0 if self.prev_error is None else (error - self.prev_error) / dt #D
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
    if dry_run:
        print("[TEST] 地面預覽不會起飛，請先按 t 關閉預覽。")
        return
    if is_busy_cmd or is_flying:
        print(f"[WARN] 忽略起飛指令 (is_busy_cmd={is_busy_cmd}, is_flying={is_flying})")
        return
    is_busy_cmd = True
    try:
        current_state = 0 # task initial
        move_dir = ROUTE_DIRECTIONS[0]
        turn_counter = 0
        completed_turns = 0
        start_marker_left = False
        marker_absent_since = None
        segment_axis = None
        print("[CMD] 發送 takeoff 指令中...")
        drone.takeoff()
        is_flying = True # 起飛，state=0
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
        time.sleep(0.2) #停0.2s等降落指令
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


def start_flight_command(target, drone):
    """保留執行緒，讓 ESC 能等起降完成再關閉連線。"""
    global flight_thread
    if is_busy_cmd or (flight_thread is not None and flight_thread.is_alive()):
        return
    flight_thread = threading.Thread(target=target, args=(drone,), daemon=True) #使用多執行緒執行起飛和降落
    flight_thread.start()


def switch_direction(new_dir, active_names, seg_elapsed, measured_axis=None):
    global move_dir, segment_start_time, turn_counter, completed_turns, start_marker_left, marker_absent_since, segment_axis
    print(f"\n[TURN >>>] {move_dir} -> {new_dir} | 本段耗時:{seg_elapsed:.2f}s | 觸發格子:{active_names}\n")
    move_dir = new_dir
    segment_axis = direction_vector(new_dir) if measured_axis is None else measured_axis.copy() # 記錄下一條膠帶的實際方向
    completed_turns += 1
    segment_start_time = time.time()
    turn_counter = 0


MANUAL_RC = {
    ord("w"): (0, 45, 0, 0), ord("s"): (0, -45, 0, 0),
    ord("a"): (-45, 0, 0, 0), ord("d"): (45, 0, 0, 0),
    ord("x"): (0, 0, 50, 0), ord("z"): (0, 0, -50, 0),
    ord("c"): (0, 0, 0, 45), ord("v"): (0, 0, 0, -45),
}


def keyboard(drone, key):
    global paused
    global is_flying, dry_run, current_state, move_dir, track_start_time, segment_start_time, turn_counter, wall_yaw, completed_turns, start_marker_left, marker_absent_since, segment_axis
    if key == ord("t") and (is_flying or is_busy_cmd or
                            (flight_thread is not None and flight_thread.is_alive())):
        print("[WARN] 飛行或執行起降指令時不能切換地面預覽。")
        return
    if dry_run and (key in MANUAL_RC or key in (ord("1"), ord("2"))):
        print("[TEST] 地面預覽不控制馬達，請先按 t 關閉預覽。")
        return
    if key == ord("1"):
        if not is_flying and not is_busy_cmd:
            paused = False
            start_flight_command(async_takeoff, drone)
    elif key == ord("2"):
        if is_flying:
            start_flight_command(async_land, drone)
    elif key == ord("3"):
        paused = not paused
        if is_flying and paused:
            drone.send_rc_control(0, 0, 0, 0)
        print("[MANUAL] 暫停懸停，再按 3 繼續" if paused else "[MANUAL] 繼續")
    elif key == ord("t"):
        dry_run = not dry_run
        paused = False
        current_state = 0
        move_dir = ROUTE_DIRECTIONS[0]
        turn_counter = 0
        completed_turns = 0
        start_marker_left = False
        marker_absent_since = None
        segment_axis = None
        print(f"\n[TEST] 地面模擬模式 (Dry-Run): {'開啟' if dry_run else '關閉'}\n")
    elif key == ord("r"):
        paused = False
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
    elif key in MANUAL_RC and is_flying and not is_busy_cmd and not paused:
        return MANUAL_RC[key]
    elif key == ord("5"):
        print(f"[QUERY] Height:{safe_get(drone.get_height)}cm | ToF:{safe_get(drone.get_distance_tof)}cm | Yaw:{safe_get(drone.get_yaw)}°")
    elif key == ord("6"):
        print(f"[QUERY] Battery:{safe_get(drone.get_battery)}% | Temp:{safe_get(drone.get_temperature)}°C")


def get_marker_pose(corners, ids, target_id, marker_length, intrinsic, distortion): #負責計算無人機與 Marker 的相對位置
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

    R, _ = cv2.Rodrigues(rvec) #計算機身是否已經平行面對牆壁
    Z_prime = np.dot(R, np.array([0, 0, 1]))
    yaw_deg = math.degrees(math.atan2(Z_prime[0], Z_prime[2]))
    return True, rvec, tvec, x_err, y_err, dist, yaw_deg


def preprocess_wall_line(bgr_frame, corners, thresh_val, morph_size): #負責把原始攝影機畫面轉換成適合偵測膠帶的二值化影像
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY) #灰階化
    blur = cv2.GaussianBlur(gray, (5, 5), 0) #高斯模糊:降低牆面紋理的影響
    _, mask = cv2.threshold(blur, thresh_val, 255, cv2.THRESH_BINARY_INV)

    if corners is not None:
        for c in corners:
            pts = c[0].astype(np.int32)
            x, y, w, h = cv2.boundingRect(pts)
            pad = 15
            cv2.rectangle( # 去除ARUCO的影響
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
            is_on = fill_ratio >= CELL_FILL_THRESH #當白色像素占該格面積 8% 以上，就將該格標記為亮起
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
    return ROUTE_DIRECTIONS[index + 1] if index + 1 < len(ROUTE_DIRECTIONS) else None


def fit_directional_line(points, segments, hint, image_center, reference=None,
                         reference_point=None, *, following=False): # 例如剛起飛時，畫面可能同時出現斜邊和底邊，該選哪條?
    """先用 Hough 選定線段，再取附近膠帶像素的中位數估計中心線。"""
    expected = hint if reference is None else reference
    diagonal = hint[0] > 0.1 and hint[1] < -0.1
    tolerance = LINE_ANGLE_TOLERANCE if diagonal else 20.0
    if reference is not None:
        tolerance = 15.0
    expected = expected / max(float(np.linalg.norm(expected)), 1e-9)
    best = None
    for endpoints in segments:
        p, q = endpoints[:2], endpoints[2:]
        vector = q - p
        length = float(np.linalg.norm(vector))
        if length < 1:
            continue
        axis = vector / length
        if float(axis @ hint) < 0: # @:內積
            axis = -axis
        # 起始斜邊必須真的朝右上，水平底邊不能因角度容許範圍而混入。
        if diagonal:
            if axis[0] <= 0 or axis[1] >= -math.sin(math.radians(8)):
                continue
        angle = math.degrees(math.acos(float(np.clip(axis @ expected, -1, 1))))
        if angle > tolerance:
            continue
        normal = np.array([-axis[1], axis[0]]) #計算計算膠帶和畫面中心的垂直距離
        error = float((p - image_center) @ normal)
        a, b = sorted((float((p - image_center) @ axis), float((q - image_center) @ axis)))
        if not following:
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
        if best is None or score < best[0]: #最後選擇分數最低的候選線段。再利用線段附近膠帶像素的中位數修正位置，讓估計的線盡量穿過膠帶中央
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
    # 保留選中的線軸，避免相鄰的邊在交點附近拉歪方向。
    point = point + normal * float(np.median((near - point) @ normal))
    distances = (points - point) @ normal
    near = points[np.abs(distances) <= LINE_BAND_HALF_WIDTH]
    along = (near - point) @ axis
    return {"point": point, "axis": axis, "normal": normal, "pixels": near,
            "end": float(np.percentile(along, 99)),
            "error": float((point - image_center) @ normal)}


def analyze_track_geometry(mask, direction, display_frame, reference_point=None): # 1.目前正在追蹤的膠帶在哪裡？2.下一條膠帶在哪裡？3.兩條膠帶的轉角距離畫面中心多遠？
    global segment_axis
    h, w = mask.shape
    mx, my = int(w * 0.125), int(h * 0.125)
    roi = mask[my:h - my, mx:w - mx] #region of interst(感興趣區域)
    rh, rw = roi.shape
    minimum_length = max(30, int(min(rw, rh) * HOUGH_MIN_LENGTH_RATIO))
    # 粗膠帶內有很多偏斜的短線。只用距離轉換的局部峰值找軸，
    # 再回到原遮罩量測中心、端點與轉角，保留實際膠帶的支撐。
    distance_map = cv2.distanceTransform(roi, cv2.DIST_L2, 5)
    peaks = cv2.dilate(distance_map, np.ones((3, 3), np.uint8))
    ridge = ((distance_map >= 2) & (distance_map <= min(rh, rw) * 0.125) &
             (distance_map >= peaks - 0.6)).astype(np.uint8)
    detected = cv2.HoughLinesP(ridge, 1, np.pi / 180, threshold=25,
                               minLineLength=minimum_length, maxLineGap=14)#找出直線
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
                                   image_center, segment_axis, reference_point) #找出目前正在追蹤的膠帶
    if current is None:
        return None
    if segment_axis is None:
        segment_axis = current["axis"].copy()
    else:
        blended = segment_axis * 0.8 + current["axis"] * 0.2
        segment_axis = blended / max(float(np.linalg.norm(blended)), 1e-9)
    # 最後一段仍可用斜邊辨認左下角，但不再切回第一段。
    wanted = next_direction(direction) or ROUTE_DIRECTIONS[0] #找下一段
    hint = direction_vector(wanted)
    following = fit_directional_line(points, segments, hint, image_center, following=True)
    corner, distance, following_axis = None, None, None
    if following is not None:
        u, v = current["axis"], following["axis"] #計算兩條膠帶的交點
        matrix = np.column_stack((u, -v))
        if abs(float(np.linalg.det(matrix))) >= math.sin(math.radians(12)):
            parameters = np.linalg.solve(matrix, following["point"] - current["point"])
            candidate = current["point"] + parameters[0] * u #再解交點
            inside = mx <= candidate[0] < w - mx and my <= candidate[1] < h - my
            endpoint_matches = abs(float(parameters[0]) - current["end"]) <= max(28, min(h, w) * 0.045)
            forward_support = (following["pixels"] - candidate) @ v
            # 下一條膠帶必須從交點附近連續延伸，不能只靠遠方的平行線。
            extent = min(rh, rw) * 0.10
            bins, _ = np.histogram(forward_support, bins=4, range=(0, extent))
            supports_next = np.all(bins >= 5) and np.count_nonzero(forward_support >= extent) >= 10
            x, y = np.rint(candidate).astype(int)
            radius = CORNER_LINK_TOLERANCE
            neighborhood = mask[max(0, y - radius):min(h, y + radius + 1),
                                max(0, x - radius):min(w, x + radius + 1)]
            linked = neighborhood.size > 0 and cv2.countNonZero(neighborhood) >= 25
            if inside and endpoint_matches and supports_next and linked: #全部都true才認定是轉角
                # inside	交點位於影像 ROI 中
                # endpoint_matches	交點接近目前膠帶的末端
                # supports_next	下一條膠帶確實從交點附近持續延伸
                # linked	交點周圍存在足夠的膠帶像素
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


def diagonal_rc(velocity, speed, minimum):
    """限制修正角度，避免法向置中完全抵消沿線的向右或上升分量。"""
    angle = math.atan2(-velocity[1], velocity[0])
    limit = math.asin(min(minimum / speed, math.sqrt(0.5)))
    angle = max(limit, min(math.pi / 2 - limit, angle))
    return round(speed * math.cos(angle)), round(speed * math.sin(angle))

 
def plan_start_entry(geometry): #無人機剛完成 Marker 對齊時，應該如何從起點進入右上斜邊？
    """以右上方可見的膠帶為依據，朝前方的中心線進入，避開最近的膠帶邊緣。"""
    if geometry is None:
        return None
    delta = geometry["pixels"] - geometry["image_center"]
    forward = delta @ geometry["axis"]
    valid = (forward > 12) & (delta[:, 0] > 6) & (delta[:, 1] < -6)
    if np.count_nonzero(valid) < 30: #沒有足夠的膠帶向素，直接否決起步指令
        return None
    # ArUco 遮罩可能挖掉近端，將前視距限制在有像素支撐的範圍內。
    near, far = np.percentile(forward[valid], [10, 90])
    lookahead = np.clip(geometry["along_scale"] * START_LOOKAHEAD_RATIO, near, far)
    target = geometry["axis"] * lookahead + geometry["normal"] * geometry["error"] #建立目標向量，目標向量=沿線前進向量+垂直置中向量
    return diagonal_rc(target, START_LINE_SPEED, DIAGONAL_MIN_RC)


def plan_line_motion(geometry, direction, now=None, recovery=None):
    """沿實測線軸前進；偏線法向置中，可見轉角小幅超過時限時回正。"""
    # lr	左右飛行控制量
    # ud	上下飛行控制量
    # phase	目前循線動作的名稱
    # ready	是否已符合轉彎的幾何條件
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
                  else float(np.clip(error * CENTER_KP, -CENTER_MAX, CENTER_MAX))) #計算置中修正量:無人機需要沿著膠帶的法向量移動，修正目前的偏差
    speed, phase = LINE_SPEED, "FOLLOW"
    if normalized_error > CENTER_STOP_RATIO: #偏差超過 7% 時，停止沿著賽道推進，先置中
        speed, phase = 0, "RECENTER"
    elif normalized_error > CENTER_SLOW_RATIO: #偏差超過 2.5% 時，降低推進速度
        speed, phase = LINE_SLOW_SPEED, "CENTER SLOW"
    distance = geometry["corner_distance"] # 判斷是否接近轉角
    capture = TURN_CAPTURE_RATIO * geometry["along_scale"]
    recover_target = CENTER_DEADBAND_RATIO * geometry["along_scale"]
    ready = False
    if distance is not None:
        if distance < -CORNER_RECOVER_LIMIT_RATIO * geometry["along_scale"]:
            recovery["blocked"] = True
            return 0, 0, "CORNER TOO FAR - HOVER", False
        recovering = distance < -capture or (started is not None and distance < -recover_target) # 飛過轉角的修正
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
            approach = max(5, round(CORNER_APPROACH_SPEED * min(1.0, remaining / span)))
            speed = min(speed, approach)
            if phase == "FOLLOW":
                phase = "CORNER SLOW"
        if not recovering and abs(distance) <= capture: # 抵達轉角
            speed = 0
            ready = normalized_error <= CENTER_SLOW_RATIO
            phase = "CORNER CONFIRM" if ready else "CORNER RECENTER"
    elif started is not None:
        return 0, 0, "RECOVER CORNER LOST - HOVER", False
    elif geometry["front_extent"] < capture:
        return 0, 0, "END OF LINE - HOVER", False
    if direction == "UP_RIGHT" and speed > 0:
        # 斜邊偏線時仍需有足夠的切向速度，否則即使箭頭朝右上也可能下沉。
        near_corner = distance is not None and distance <= TURN_SLOW_RATIO * geometry["along_scale"]
        if not near_corner:
            speed = max(speed, LINE_SPEED * 0.8)
        velocity = geometry["axis"] * speed + geometry["normal"] * correction
        lr, ud = diagonal_rc(velocity, speed, min(DIAGONAL_MIN_RC, speed * 0.4))
        return lr, ud, phase, ready
    image_velocity = geometry["axis"] * speed + geometry["normal"] * correction
    # 影像 +y 向下，Tello 的 +UD 向上。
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
    print("快捷鍵: [1]起飛 [2]降落 [3]暫停/繼續 [t]地面模擬 [r]重置 [n]跳下一狀態 [5]查高度 [ESC]降落退出")
    print("=" * 65)
    drone.streamon()
    time.sleep(2)
    frame_read = drone.get_frame_read()

    target_reached_counter = 0
    last_debug_print = 0.0
    previous_frame = None
    last_frame_at = time.time()
    last_stale_stop = 0.0
    manual_rc = None
    corner_recovery = {}
    recovery_key = None
    turn_handoff = None
    start_entry_epoch = None
    start_entry_done = False

    try:
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key != 255:
                manual_rc = keyboard(drone, key)
                if key in map(ord, "123trnb") or manual_rc is not None:
                    target_reached_counter = turn_counter = 0
                    if turn_handoff is not None:
                        turn_handoff["count"] = 0
                        if key == ord("3") and not paused and not turn_handoff.get("expired"):
                            turn_handoff["started_at"] = time.time()
                    for pid in (x_pid, y_pid, z_pid, yaw_pid):
                        pid.reset()
            now = time.time()
            frame = frame_read.frame
            # DJITelloPy 在每次解碼後才更換 ndarray。舊幀不再累計確認或重跑 PID。
            if frame is None or frame is previous_frame:
                if now - last_frame_at >= FRAME_TIMEOUT and now - last_stale_stop >= 0.1:
                    last_stale_stop = now
                    target_reached_counter = turn_counter = 0
                    marker_absent_since = None
                    manual_rc = None
                    if turn_handoff is not None:
                        turn_handoff["count"] = 0
                    if is_flying and not dry_run and not is_busy_cmd:
                        drone.send_rc_control(0, 0, 0, 0)
                    if now - last_debug_print >= DEBUG_LOG_INTERVAL:
                        print("[WARN] 影像停更，暫停移動，等待新影格。")
                        last_debug_print = now
                        if previous_frame is not None:
                            frozen = cv2.cvtColor(previous_frame, cv2.COLOR_RGB2BGR)
                            cv2.putText(frozen, "STALE VIDEO - HOVER", (15, 55),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                            cv2.imshow("Lab10 Triangle Line Follower", frozen)
                continue
            previous_frame = frame
            last_frame_at = now

            display_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)

            corners, ids, _ = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)
            thresh_val = cv2.getTrackbarPos("BlackThresh", "Tuning")
            morph_size = cv2.getTrackbarPos("MorphKernel", "Tuning")
            line_mask = preprocess_wall_line(display_frame, corners, thresh_val, morph_size)
            if ids is not None:
                aruco.drawDetectedMarkers(display_frame, corners, ids)
            _, active_names, _, _, _ = analyze_nine_grid(line_mask, display_frame)

            curr_yaw = safe_get(drone.get_yaw, 0)
            vx = safe_get(drone.get_speed_x, 0)
            height_cm = safe_get(drone.get_height, 0)

            lr_speed, fwd_speed, up_speed, yaw_speed = 0, 0, 0, 0
            status_text = "Waiting..."
            debug_detail = ""

            # ==========================================================
            # State 0 & 1: 尋找並對準牆上 ArUco ID 4
            # ==========================================================
            if paused or is_busy_cmd or manual_rc is not None:
                target_reached_counter = turn_counter = 0
                marker_absent_since = None
                status_text = "PAUSED - 3 to resume" if paused else ("MANUAL" if manual_rc else "TAKEOFF / LAND")
                debug_detail = status_text
            elif current_state in [0, 1]:
                found, rvec, tvec, x_err, y_err, dist, yaw_deg = get_marker_pose(
                    corners, ids, ARUCO_ID, MARKER_LENGTH, intrinsic, distortion
                )
                if found:
                    if current_state == 0:
                        print(f"\n[STATE 0 -> 1] 偵測到 ArUco ID {ARUCO_ID} | 初始距離:{dist:.1f}cm | X:{x_err:.1f} | Y:{y_err:.1f}")
                    current_state = 1
                    aruco.drawAxis(display_frame, intrinsic, distortion, rvec, tvec, 10)
                    z_err = dist - WALL_TARGET_DIST
                    yaw_diff = yaw_deg % 360 - 180

                    lr_speed = x_pid.update(x_err) #透過pid計算控制量
                    up_speed = y_pid.update(y_err)
                    fwd_speed = z_pid.update(z_err) if AUTO_DEPTH_CONTROL else 0
                    yaw_speed = yaw_pid.update(yaw_diff) if abs(yaw_diff) > 3 else 0

                    ok_z = (not AUTO_DEPTH_CONTROL) or abs(z_err) <= 15.0 #判斷是否有對齊
                    ok_x = abs(x_err) <= MARKER_XY_TOLERANCE
                    ok_y = abs(y_err) <= MARKER_XY_TOLERANCE
                    ok_yaw = abs(yaw_diff) <= MARKER_YAW_TOLERANCE
                    is_aligned = ok_z and ok_x and ok_y and ok_yaw

                    target_reached_counter = target_reached_counter + 1 if (is_flying or dry_run) and is_aligned else 0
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
                        for pid in (x_pid, y_pid, z_pid, yaw_pid):
                            pid.reset()
                        move_dir = ROUTE_DIRECTIONS[0]
                        wall_yaw = curr_yaw
                        track_start_time = now
                        segment_start_time = now
                        current_state = 2
                        lr_speed = up_speed = fwd_speed = yaw_speed = 0
                        status_text = "S2[UP_RIGHT] START - HOLD"
                        print(f"\n[STATE 1 -> 2] ArUco ID {ARUCO_ID} 對齊完成！鎖定基準 wall_yaw={wall_yaw}°, 開始往 {move_dir} 追線\n")
                else:
                    target_reached_counter = 0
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
                next_dir = next_direction(move_dir)
                can_turn = next_dir is not None and seg_elapsed >= min_seg_req

                found_end, _, _, _, _, marker_dist, _ = get_marker_pose(
                    corners, ids, ARUCO_ID, MARKER_LENGTH, intrinsic, distortion
                )
                if not found_end: # 記錄第一次看不到 Marker 的時間
                    if marker_absent_since is None:
                        marker_absent_since = now
                    if now - marker_absent_since >= START_ABSENT_TIME:
                        start_marker_left = True
                else:
                    marker_absent_since = None
                # 同一個 ID 4 兼作起終點。離開起點且完成前兩彎後，才在底邊收尾。
                finish_leg = move_dir == "LEFT" and completed_turns >= 2
                if (found_end and start_marker_left and finish_leg and
                        turn_handoff is None and seg_elapsed >= MIN_SEGMENT_TIME):
                    print(f"\n[STATE 2 -> 3] 偵測到終點 ArUco ID {ARUCO_ID} (總飛行:{elapsed:.1f}s) -> 進入降落對齊\n")
                    target_reached_counter = 0
                    current_state = 3
                    if is_flying and not dry_run:
                        drone.send_rc_control(0, 0, 0, 0)
                    continue

                # 1. IMU 航向角鎖定
                yaw_hold_err = (wall_yaw - curr_yaw + 180) % 360 - 180
                yaw_speed = int(max(-20, min(20, yaw_hold_err * YAW_HOLD_KP)))

                # 沿牆面只用 LR/UD，不能把 vgx 直接當作離牆速度而命令後退。
                fwd_speed = 0

                reference_point = turn_handoff["reference"] if turn_handoff is not None else None
                geometry = analyze_track_geometry(line_mask, move_dir, display_frame, reference_point)
                lr_speed, up_speed, line_phase, turn_cond = plan_line_motion(
                    geometry, move_dir, now, corner_recovery)
                if (not start_entry_done and move_dir == ROUTE_DIRECTIONS[0] 
                        and turn_handoff is None and geometry is not None):  # 必須同時滿足：1. 還沒有成功進入斜邊。2. 目前希望往右上飛。3. 沒有正在進行轉彎後置中。4. 有成功偵測到膠帶。
                    distance = geometry["corner_distance"]
                    near_first_corner = (distance is not None and
                                         distance <= TURN_SLOW_RATIO * geometry["along_scale"])
                    centered = abs(geometry["error"]) / geometry["cross_scale"] <= CENTER_SLOW_RATIO
                    if near_first_corner:
                        start_entry_done = True
                    elif line_phase in ("FOLLOW", "CENTER SLOW", "RECENTER"):
                        entry = plan_start_entry(geometry)
                        if entry is not None:
                            lr_speed, up_speed = entry
                            turn_cond = False
                            line_phase = "START ENTER DIAGONAL"
                            if centered:
                                start_entry_done = True
                        else:
                            lr_speed, up_speed = 0, 0
                            line_phase = "NO UP-RIGHT TARGET - HOVER"
                if turn_handoff is not None: # 上一個階段剛完成一次方向切換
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
                        turn_handoff["reference"] = geometry["anchor"].copy()
                        turn_handoff["count"] = (turn_handoff["count"] + 1
                                                 if ratio <= CENTER_SLOW_RATIO else 0)
                        if turn_handoff["count"] >= TURN_ALIGN_CONFIRM_FRAMES:
                            turn_handoff = None
                            lr_speed, up_speed = 0, 0
                            line_phase = "NEW EDGE CENTERED - HOLD"
                if finish_leg and turn_cond:
                    lr_speed = up_speed = 0
                    line_phase = "FINISH - WAIT FOR ID4"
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
                    turn_counter = 0

                cross_error = geometry["error"] if geometry is not None else None
                corner_distance = geometry["corner_distance"] if geometry is not None else None
                cross_text = "NA" if cross_error is None else f"{cross_error:+.0f}"
                corner_text = "NA" if corner_distance is None else f"{corner_distance:+.0f}"
                depth_text = f"{marker_dist:.0f}cm" if found_end else "--"
                status_text = f"S2[{move_dir}] {line_phase} | Cross:{cross_text}px Corner:{corner_text}px | ID4 Z:{depth_text}"
                debug_detail = (
                    f"Dir:{move_dir} SegT:{seg_elapsed:.1f}/{min_seg_req:.1f}s({'可轉' if can_turn else '鎖定'}) | "
                    f"Phase:{line_phase} Cross:{cross_text}px Corner:{corner_text}px Turns:{completed_turns} StartLeft:{start_marker_left} | "
                    f"Grid:{active_names} ID4 Z:{depth_text} | "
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
                    yaw_diff = yaw_deg % 360 - 180
                    lr_speed = x_pid.update(x_err)
                    up_speed = y_pid.update(y_err)
                    fwd_speed = z_pid.update(z_err) if AUTO_DEPTH_CONTROL else 0
                    yaw_speed = yaw_pid.update(yaw_diff) if abs(yaw_diff) > 3 else 0

                    is_centered = ((abs(x_err) <= MARKER_XY_TOLERANCE) and
                                   (abs(y_err) <= MARKER_XY_TOLERANCE)
                                   and ((not AUTO_DEPTH_CONTROL) or abs(z_err) <= 15.0)
                                   and (abs(yaw_diff) <= MARKER_YAW_TOLERANCE))
                    target_reached_counter = target_reached_counter + 1 if (is_flying or dry_run) and is_centered else 0
                    status_text = f"S3[Align Land] X:{x_err:.0f} Y:{y_err:.0f} ({target_reached_counter}/10)"
                    debug_detail = f"End ID4 | Dist:{dist:.1f} X:{x_err:+.1f} Y:{y_err:+.1f} LandCnt:{target_reached_counter}/10"

                    if (is_flying or dry_run) and target_reached_counter >= 10:
                        current_state = 4
                        lr_speed = up_speed = fwd_speed = yaw_speed = 0
                        if dry_run:
                            print(f"\n[DRY-RUN] 到達終點 ID {ARUCO_ID}，模擬降落完成！\n")
                        else:
                            print(f"\n[STATE 3 -> 4] 到達終點 ID {ARUCO_ID}，執行降落！\n")
                            start_flight_command(async_land, drone)
                else:
                    target_reached_counter = 0
                    lr_speed, up_speed, fwd_speed, yaw_speed = 0, 0, 0, 0
                    status_text = f"S3: Lost End ID {ARUCO_ID} - HOVER"
                    debug_detail = f"S3 Lost ID {ARUCO_ID}, hover for re-acquisition"

            elif current_state == 4:
                status_text = "S4: Still flying - press 2 to land" if is_flying else "S4: Track complete!"
                debug_detail = status_text

            # 控制、終端與畫面共用同一組四軸值，區分 SDK 指令與地面預覽。
            rc = manual_rc or (lr_speed, fwd_speed, up_speed, yaw_speed)
            rc_tag = "PLAN" if dry_run else "IDLE"
            if is_flying and not dry_run and not is_busy_cmd and current_state < 4:
                drone.send_rc_control(*rc)
                rc_tag = "MANUAL" if manual_rc else "AUTO"
            elif not dry_run:
                rc = (0, 0, 0, 0)
            manual_rc = None
            lr, fb, ud, yaw = rc
            rc_text = f"{rc_tag} RC [LR:{lr:+d} FB:{fb:+d} UD:{ud:+d} YAW:{yaw:+d}]"
            if now - last_debug_print >= DEBUG_LOG_INTERVAL:
                last_debug_print = now
                mode_str = "DRY" if dry_run else ("FLY" if is_flying else "IDL")
                print(f"[{mode_str}|S{current_state}] {debug_detail} => {rc_text}")

            mode_tag = "DRY-RUN" if dry_run else ("FLYING" if is_flying else "IDLE")
            cv2.putText(display_frame, f"[{mode_tag}] State: {current_state} | Dir: {move_dir} | Active: {','.join(active_names)}",
                        (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 200, 0), 2)
            cv2.putText(display_frame, status_text,
                        (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
            color = (0, 165, 255) if dry_run else (255, 255, 0)
            cv2.putText(display_frame, f"{rc_text} H:{height_cm}cm Yaw:{curr_yaw}",
                        (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)
            if lr or ud:
                cx, cy = display_frame.shape[1] // 2, display_frame.shape[0] // 2
                cv2.arrowedLine(display_frame, (cx, cy), (cx + 5 * lr, cy - 5 * ud),
                                color, 4, tipLength=0.25)

            cv2.imshow("Lab10 Triangle Line Follower", display_frame)
            cv2.imshow("Binary Mask (No Wood Grain)", line_mask)

    except KeyboardInterrupt:
        print("[INFO] 結束控制")
    finally:
        if flight_thread is not None:
            flight_thread.join()
        if is_flying:
            async_land(drone)
        drone.streamoff()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
