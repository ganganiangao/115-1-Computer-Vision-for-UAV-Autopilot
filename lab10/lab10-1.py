"""Lab10：Tello 前視鏡頭追蹤牆面黑膠帶，使用 3 x 3 九宮格感測器。

依據 lab10.pptx：ArUco 對齊起飛後的位置、水平／垂直／斜線、不回頭、
終點 ArUco 降落。補充賽道：rectangle 起終點 ID 2，triangle 起終點 ID 4。

執行（在已安裝 opencv-contrib-python、numpy、djitellopy 的 uav 環境）：
  python lab10/lab10-1.py --course rectangle --direction right
  python lab10/lab10-1.py --course triangle --direction up-right
  python lab10/lab10-1.py --source webcam     # 電腦相機預覽，不連無人機
  python lab10/lab10-1.py --video wall.mp4    # 影片預覽，不連無人機
  python lab10/lab10-1.py --self-test         # 合成影像／狀態機測試，不起飛

手動控制沿用 midterm/m1.py 的 keyboard() 按鍵、RC 方向與速度：
  1 起飛並從狀態 0 開始；2 降落；3 急停懸停；ESC 降落退出。
  w/s 前後 45；a/d 左右 45；x/z 上下 50；c/v 右轉／左轉 RC 45。
  5 查詢高度；6 查詢電量；r 重置狀態 0；b 上一關；n 下一關。
  Lab10 狀態：0 起點對齊、1 循線、2 終點對齊、3 降落完成。
  手動移動後保持該 RC 指令，按 3 停止；用 r/b/n 恢復指定自動階段。
  i/l/k/j 額外指定下一個路口向上／右／下／左；q 亦可降落退出。
  視窗須取得焦點；Threshold 視窗滑桿調整黑色門檻與格子啟用比例。

可調項：--speed、--turn-speed 為 RC 指令，不是校正過的 cm/s。
--junction 決定 T 字預設分支，--route right,up,left 指定各分岔的絕對方向。
--direction 指畫面上的移動方向；預設 right，依現場起點貼線方向設定。
循線時 FB=0、YAW=0，以左右／升降沿牆面移動，機頭持續面向牆。
黑線影像不能提供離牆距離：先手動調好距離與朝向，再按 r 回到起點對齊。
預設起點也不控制前後；--align-depth 才啟用 marker 寬度比例控制，
--marker-width 是指定處理解析度下的像素寬度參考，並非公分測距。

九宮格由左至右、由上至下編號 1..9：第一列 1/2/3、中列 4/5/6、末列 7/8/9。
九宮格負責量測黑線比例；骨架路徑的前瞻點讓轉角沿線走、避免直切轉角。
路口依使用者策略選路，九個感測區本身無法知道哪條分支才是指定賽道。
起終點同 ID：必須看到起點、確實消失一段時間、循線超過最短時間，
再連續看到該 ID 且置中才降落。這仍不能證明已走完整圈，時間須依場地調整。
參數為範例起點，未經實飛驗證；細線寬度、光線與牆面紋路需用預覽校正。
"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import time

import cv2
import numpy as np


WINDOW = "Lab10-1 | camera and 9 sensors"
MASK_WINDOW = "Lab10-1 | Threshold"
COURSE_IDS = {"rectangle": 2, "triangle": 4}
# 影像座標：右為 +X、下為 +Y；RC 左右向右為正、升降向上為正。
DIRECTIONS = {
    "up": (0, -1), "up-right": (1, -1), "right": (1, 0),
    "down-right": (1, 1), "down": (0, 1), "down-left": (-1, 1),
    "left": (-1, 0), "up-left": (-1, -1),
}
NEIGHBORS = tuple((dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                  if dx or dy)


def unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


@dataclass(frozen=True)
class RC:
    lr: int = 0
    fb: int = 0
    ud: int = 0
    yaw: int = 0

    def values(self):
        return tuple(int(np.clip(v, -100, 100))
                     for v in (self.lr, self.fb, self.ud, self.yaw))


ZERO = RC()


@dataclass
class Marker:
    marker_id: int
    center: np.ndarray
    width: float
    corners: np.ndarray


@dataclass
class LineView:
    mask: np.ndarray                 # 原圖尺寸，白色代表黑膠帶
    selected: np.ndarray             # 只保留追蹤中的連通線段，ROI 座標
    skeleton: np.ndarray
    active: np.ndarray               # 3 x 3 bool
    ratios: np.ndarray               # 3 x 3 黑線比例
    roi: tuple
    anchor: object
    paths: list                      # anchor 到各出口的骨架路徑
    junction_distance: float


class Vision:
    def __init__(self, args):
        self.args = args
        if not hasattr(cv2, "aruco") or not hasattr(cv2, "ximgproc"):
            raise RuntimeError("需要 opencv-contrib-python（ArUco 與 ximgproc.thinning）。")
        aruco = cv2.aruco
        self.dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
        self.parameters = (aruco.DetectorParameters() if hasattr(aruco, "ArucoDetector")
                           else aruco.DetectorParameters_create())
        self.detector = (aruco.ArucoDetector(self.dictionary, self.parameters)
                         if hasattr(aruco, "ArucoDetector") else None)

    def markers(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self.detector is None:     # 相容專案目前的 OpenCV 4.5.5
            corners, ids, _ = cv2.aruco.detectMarkers(
                gray, self.dictionary, parameters=self.parameters)
        else:
            corners, ids, _ = self.detector.detectMarkers(gray)
        result = []
        if ids is not None:
            for marker_id, points in zip(ids.flatten(), corners):
                points = points.reshape(4, 2).astype(np.float32)
                width = (np.linalg.norm(points[1] - points[0]) +
                         np.linalg.norm(points[2] - points[3])) / 2
                result.append(Marker(int(marker_id), points.mean(axis=0),
                                     float(width), points))
        return result

    def line(self, bgr, markers, threshold, ratio_threshold):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
        # Marker 的黑框不能當作線；僅遮掉已辨識到的 marker 區域。
        for marker in markers:
            center = marker.center
            polygon = center + (marker.corners - center) * 1.08
            cv2.fillConvexPoly(mask, polygon.astype(np.int32), 0)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        h, w = mask.shape
        side = int(min(h, w) * self.args.roi_fraction)
        x0, y0 = (w - side) // 2, (h - side) // 2
        roi = mask[y0:y0 + side, x0:x0 + side]
        selected = np.zeros_like(roi)
        center = np.array([(side - 1) / 2, (side - 1) / 2])
        count, labels, stats, _ = cv2.connectedComponentsWithStats(roi, 8)
        distance = cv2.distanceTransform(roi, cv2.DIST_L2, 3)
        best_score = float("inf")
        for label in range(1, count):
            area = stats[label, cv2.CC_STAT_AREA]
            if area < self.args.min_area or area > side * side * 0.40:
                continue
            yy, xx = np.nonzero(labels == label)
            # 距離轉換估計像素寬度，排除牆縫／大片暗物；不宣稱量到實際 cm。
            thickness = 2 * float(np.percentile(distance[yy, xx], 90))
            if not self.args.min_width <= thickness <= self.args.max_width:
                continue
            near = float(np.min((xx - center[0]) ** 2 + (yy - center[1]) ** 2))
            if near < best_score and near < (side * 0.36) ** 2:
                best_score = near
                selected = np.uint8(labels == label) * 255
        ratios = np.zeros((3, 3), dtype=np.float32)
        edges = np.linspace(0, side, 4, dtype=int)
        for row in range(3):
            for col in range(3):
                cell = selected[edges[row]:edges[row + 1], edges[col]:edges[col + 1]]
                ratios[row, col] = cv2.countNonZero(cell) / cell.size
        active = ratios >= ratio_threshold
        padded = cv2.copyMakeBorder(selected, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        skeleton = cv2.ximgproc.thinning(padded)[1:-1, 1:-1]
        anchor, paths, junction_distance = trace_paths(skeleton, active)
        return LineView(mask, selected, skeleton, active, ratios, (x0, y0, side),
                        anchor, paths, junction_distance)


def trace_paths(skeleton, active):
    """從最近線點走訪骨架，回傳出口路徑；以九宮格啟用狀態過濾出口。

    一個轉角的出口雖在上方，前瞻點仍沿骨架前往轉角，不直接朝出口直飛。
    """
    h, w = skeleton.shape
    cx, cy = (w - 1) / 2, (h - 1) / 2
    radius = min(h, w) * 0.40
    yy, xx = np.nonzero(skeleton)
    # 以外圍感測格中的圓環作為虛擬出口，讓閉合三角形也有前後兩條路。
    # 若只找整張 ROI 邊界，小賽道完整入鏡時會因沒有邊界出口而停住。
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    yy, xx = yy[inside], xx[inside]
    if not len(xx):
        return None, [], float("inf")
    index = np.argmin((xx - (w - 1) / 2) ** 2 + (yy - (h - 1) / 2) ** 2)
    root = (int(xx[index]), int(yy[index]))
    pixels = set(zip(xx.tolist(), yy.tolist()))
    parents = {root: None}
    distances = {root: 0}
    queue = deque([root])
    junction_distance = float("inf")
    junctions = set()
    while queue:
        x, y = point = queue.popleft()
        ring = [(x + dx, y + dy) in pixels for dx, dy in
                ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))]
        # 環上 0->1 的轉換數比鄰居總數更能區分轉角與真正的 T 字分支。
        branches = sum(not ring[i - 1] and ring[i] for i in range(8))
        if branches >= 3:
            junction_distance = min(junction_distance, distances[point])
            junctions.add(point)
        for dx, dy in NEIGHBORS:
            nxt = (x + dx, y + dy)
            if nxt in pixels and nxt not in parents:
                parents[nxt] = point
                distances[nxt] = distances[point] + 1
                queue.append(nxt)
    # 圓環的各段白線就是出口；圈內真正的線端點也可低速接近。
    exits = np.zeros_like(skeleton)
    for x, y in parents:
        degree = sum((x + dx, y + dy) in pixels for dx, dy in NEIGHBORS)
        if radius - math.hypot(x - cx, y - cy) <= 2 or degree == 1:
            exits[y, x] = 255
    n, labels, _, _ = cv2.connectedComponentsWithStats(exits, 8)
    paths = []
    for label in range(1, n):
        ey, ex = np.nonzero(labels == label)
        points = [(int(x), int(y)) for x, y in zip(ex, ey)]
        end = max(points, key=lambda p: distances.get(p, -1))
        col, row = min(2, end[0] * 3 // w), min(2, end[1] * 3 // h)
        if not active[row, col] or distances.get(end, 0) < 8:
            continue
        path = []
        point = end
        while point is not None:
            path.append(point)
            point = parents[point]
        # 尖銳三角形的粗膠帶經細線化，頂端可能長出幾像素的短刺。
        # 這不是 T 字分支；移除終點到分岔點非常短的內部死路。
        if radius - math.hypot(end[0] - cx, end[1] - cy) > 2:
            spur_length = max(12, round(h * 0.05))
            if any(point in junctions for point in path[:spur_length]):
                continue
        paths.append(np.asarray(path[::-1], dtype=np.float64))
    return np.asarray(root, dtype=np.float64), paths, junction_distance


class LineFollower:
    def __init__(self, args):
        self.args = args
        self.reset()

    def reset(self):
        self.heading = unit(DIRECTIONS[self.args.direction])
        self.route_index = 0
        self.pending_choice = None
        self.junction_locked = False
        self.lock_direction = None
        self.clear_since = None
        self.previous_rc = np.zeros(2)
        self.previous_time = None
        self.target = None
        self.message = "WAIT LINE"

    def stop(self):
        self.previous_rc[:] = 0
        self.previous_time = None
        self.target = None

    def update(self, view, now):
        self.target = None
        if view.anchor is None or not view.paths:
            self.stop()
            self.message = "LINE LOST / ENDPOINT: HOVER"
            return ZERO
        candidates = []
        for path in view.paths:
            first = unit(path[min(12, len(path) - 1)] - path[0])
            last = unit(path[-1] - path[max(0, len(path) - 15)])
            candidates.append((path, first, last))
        # 排除「最接近來時路」的分支（遠方分岔可能共用同一段來時路）。
        # 三角形頂角可能需要轉 120 度，
        # 不能把所有大於 90 度的合法轉角都當成回頭而停住。
        back = min(range(len(candidates)),
                   key=lambda i: float(candidates[i][1] @ self.heading))
        if float(candidates[back][1] @ self.heading) < -0.25:
            back_direction = candidates[back][1]
            candidates = [item for item in candidates
                          if float(item[1] @ back_direction) < 0.90]
        if not candidates:
            self.stop()
            self.message = "ONLY RETURN PATH: HOVER"
            return ZERO
        near_junction = view.junction_distance <= self.args.lookahead * 2
        if self.junction_locked:
            if not near_junction:
                if self.clear_since is None:
                    self.clear_since = now
                if now - self.clear_since >= 0.6:
                    self.junction_locked = False
                    self.lock_direction = None
            else:
                self.clear_since = None
        if near_junction and len(candidates) >= 2 and not self.junction_locked:
            choice = self.pending_choice
            if choice is None and self.route_index < len(self.args.route):
                choice = self.args.route[self.route_index]
            if choice is None:
                choice = self.args.junction
            preferred = self.heading if choice == "straight" else unit(DIRECTIONS[choice])
            chosen = max(candidates, key=lambda item: float(item[2] @ preferred))
            self.lock_direction = chosen[2]
            self.junction_locked = True
            self.clear_since = None
            self.pending_choice = None
            self.route_index += 1
        preferred = self.lock_direction if self.junction_locked else self.heading
        path, first, last = max(candidates, key=lambda item: (
            float(item[2] @ preferred), float(item[1] @ self.heading)))
        target = path[min(self.args.lookahead, len(path) - 1)]
        tangent = unit(target - view.anchor)
        self.target = target
        side = view.roi[2]
        offset = view.anchor - np.array([(side - 1) / 2] * 2)
        # 只修正垂直於膠帶的偏差，避免沿線的置中項抵銷前進。
        cross_error = offset - tangent * float(offset @ tangent)
        turning = float(tangent @ self.heading) < 0.85 or near_junction
        speed = self.args.turn_speed if turning else self.args.speed
        image_velocity = speed * tangent + self.args.center_kp * cross_error
        desired = np.array([image_velocity[0], -image_velocity[1]])
        desired = np.clip(desired, -self.args.max_rc, self.args.max_rc)
        dt = 1 / 20 if self.previous_time is None else min(0.2, max(0.001, now - self.previous_time))
        # 平順化只限制正常移動；失線／手動停止直接歸零。
        step = self.args.slew * dt
        self.previous_rc += np.clip(desired - self.previous_rc, -step, step)
        self.previous_time = now
        self.heading = tangent
        self.message = "JUNCTION" if self.junction_locked else ("CORNER" if turning else "FOLLOW")
        return RC(lr=round(self.previous_rc[0]), ud=round(self.previous_rc[1]))


class Mission:
    """純決策狀態機，無硬體呼叫；手動接管會清掉自動命令與對齊計時。"""
    def __init__(self, args):
        self.args = args
        self.marker_id = COURSE_IDS[args.course]
        self.follower = LineFollower(args)
        self.current_state = 0
        self.mode = "MANUAL"
        self.message = "1 takeoff; r reset; b previous; n next"
        self.confirm_since = None
        self.follow_since = None
        self.absent_since = None
        self.saw_start = False
        self.end_armed = False
        self.land_requested = False

    def manual(self, message="MANUAL"):
        self.mode = "MANUAL"
        self.message = message
        self.confirm_since = None
        self.land_requested = False
        self.follower.stop()

    def start(self, now, skip_align=False):
        self.follower.reset()
        self.confirm_since = None
        self.follow_since = now if skip_align else None
        self.absent_since = None
        self.saw_start = False
        self.end_armed = False
        self.land_requested = False
        self.mode = "FOLLOW" if skip_align else "ALIGN_START"
        self.current_state = 1 if skip_align else 0
        self.phase_since = now

    def set_state(self, state, now):
        """對應期中 r/b/n；Lab10 使用 0..3 四個階段。"""
        state = max(0, min(3, state))
        if state <= 1:
            saw_start = self.saw_start
            self.start(now, skip_align=state == 1)
            if state == 1:
                self.saw_start = saw_start
        else:
            self.current_state = state
            self.mode = "ALIGN_END" if state == 2 else "DONE"
            self.phase_since = now
            self.confirm_since = None
            self.follower.stop()
            self.land_requested = state == 3
        self.message = "STATE %d" % state

    def update(self, view, markers, shape, now):
        marker = max((m for m in markers if m.marker_id == self.marker_id),
                     key=lambda m: m.width, default=None)
        if self.mode == "MANUAL" or self.mode == "DONE":
            return ZERO
        if self.mode == "ALIGN_START":
            if now - self.phase_since > self.args.align_timeout:
                self.manual("START ALIGN TIMEOUT: press g to retry")
                return ZERO
            return self.align(marker, shape, now, at_end=False)
        if self.mode == "FOLLOW":
            if marker is not None:
                self.saw_start = True
                self.absent_since = None
            elif self.saw_start:
                if self.absent_since is None:
                    self.absent_since = now
                if now - self.absent_since >= self.args.start_absent:
                    self.end_armed = True
            if (self.end_armed and marker is not None and
                    now - self.follow_since >= self.args.min_follow_seconds):
                self.mode = "ALIGN_END"
                self.current_state = 2
                self.phase_since = now
                self.confirm_since = None
                self.follower.stop()
                return self.align(marker, shape, now, at_end=True)
            command = self.follower.update(view, now)
            self.message = self.follower.message
            return command
        # 終點短暫漏偵測時停止，連續置中計時歸零，不沿用舊位置。
        if now - self.phase_since > self.args.align_timeout:
            self.manual("END ALIGN TIMEOUT: MANUAL")
            return ZERO
        return self.align(marker, shape, now, at_end=True)

    def align(self, marker, shape, now, at_end):
        if marker is None:
            self.confirm_since = None
            self.message = "WAIT TARGET ID %d" % self.marker_id
            return ZERO
        h, w = shape[:2]
        error = (marker.center - np.array([w / 2, h / 2])) / np.array([w / 2, h / 2])
        depth_error = (self.args.marker_width - marker.width) / self.args.marker_width
        depth_enabled = self.args.align_depth and not at_end
        aligned = np.max(np.abs(error)) < 0.10 and (not depth_enabled or abs(depth_error) < 0.15)
        self.message = "%s ID %d" % ("END" if at_end else "START", self.marker_id)
        if aligned:
            if self.confirm_since is None:
                self.confirm_since = now
            if now - self.confirm_since >= self.args.confirm_seconds:
                if at_end:
                    self.mode = "DONE"
                    self.current_state = 3
                    self.message = "END CONFIRMED: LAND"
                    self.land_requested = True
                else:
                    self.mode = "FOLLOW"
                    self.current_state = 1
                    self.follow_since = now
                    self.saw_start = True
                    self.message = "START ALIGNED: FOLLOW"
            return ZERO
        self.confirm_since = None
        return RC(lr=round(np.clip(32 * error[0], -12, 12)),
                  fb=round(np.clip(25 * depth_error, -8, 8)) if depth_enabled else 0,
                  ud=round(np.clip(-32 * error[1], -12, 12)))


class Flight:
    """起降在單一背景工作執行，主執行緒仍能接收停止／降落按鍵。"""
    def __init__(self, drone=None):
        self.drone = drone
        self.airborne = False
        self.error = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.takeoff_future = None
        self.land_future = None
        self.manual_command = ZERO

    @property
    def busy(self):
        return any(f is not None and not f.done()
                   for f in (self.takeoff_future, self.land_future))

    def takeoff(self):
        if self.airborne or self.busy:
            return
        self.error = None
        def action():
            # 發出起飛後即視為可能在空中，逾時也保留降落能力。
            self.airborne = True
            try:
                if self.drone is not None:
                    self.drone.takeoff()
            except Exception as exc:
                self.error = "Takeoff: %s" % exc
        self.takeoff_future = self.pool.submit(action)

    def land(self):
        if self.land_future is not None and not self.land_future.done():
            return
        if not self.airborne and not self.busy:
            return
        self.error = None
        def action():
            try:
                if self.drone is not None:
                    self.drone.send_rc_control(*ZERO.values())
                    self.drone.land()
                self.airborne = False
            except Exception as exc:
                self.error = "Land: %s" % exc
        self.land_future = self.pool.submit(action)

    def send(self, command):
        if self.drone is not None and self.airborne and not self.busy:
            self.drone.send_rc_control(*command.values())

    def send_rc_control(self, lr, fb, ud, yaw):
        """讓期中 keyboard() 的直接 RC 呼叫可用於實機及離線預覽。"""
        self.manual_command = RC(lr, fb, ud, yaw)
        self.send(self.manual_command)

    def get_height(self):
        return self.drone.get_height() if self.drone is not None else 0

    def get_battery(self):
        return self.drone.get_battery() if self.drone is not None else 0

    def close(self):
        self.land()
        self.pool.shutdown(wait=True)
        if self.airborne:
            print("[LAND] Landing was not confirmed:", self.error)


"""
#  手動控制（參考 midterm/m1.py）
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
   [c] 順時針右轉，RC 45
   [v] 逆時針左轉，RC -45
=======================================================================
期中實際呼叫 send_rc_control，因此 c/v 的 45 是 RC 值，不是固定旋轉 45 度。
"""


def keyboard(drone, key, mission, now):
    """沿用期中 keyboard() 的按鍵分支；狀態操作接到 Lab10 的 Mission。

    drone 是 Flight，將 send_rc_control/get_height/get_battery 轉交 Tello；
    takeoff/land 使用既有背景起降工作，避免阻塞影像與鍵盤迴圈。
    """
    fb_speed = 45
    lf_speed = 45
    ud_speed = 50
    degree = 45

    if key == ord("1"):
        if not drone.airborne and not drone.busy:
            drone.manual_command = ZERO
            mission.set_state(0, now)
            drone.takeoff()
    elif key == ord("2"):
        mission.manual("LANDING")
        drone.send_rc_control(0, 0, 0, 0)
        if drone.airborne or drone.busy:
            drone.land()
    elif key == ord("3"):
        mission.manual("HOVER / MANUAL")
        drone.send_rc_control(0, 0, 0, 0)
        print("[MANUAL] Emergency Hover Stop!")
    elif key == ord("r"):
        drone.send_rc_control(0, 0, 0, 0)
        mission.set_state(0, now)
        print("[INFO] State reset to 0")
    elif key == ord("n"):
        drone.send_rc_control(0, 0, 0, 0)
        mission.set_state(mission.current_state + 1, now)
        print("[MANUAL] Forced jump to STATE %d" % mission.current_state)
        if mission.current_state == 3:
            mission.land_requested = False
            drone.land()
    elif key == ord("b"):
        drone.send_rc_control(0, 0, 0, 0)
        mission.set_state(max(0, mission.current_state - 1), now)
        print("[MANUAL] Forced back to STATE %d" % mission.current_state)
    elif key == ord("w"):
        mission.manual("MANUAL: FORWARD")
        drone.send_rc_control(0, fb_speed, 0, 0)
    elif key == ord("s"):
        mission.manual("MANUAL: BACK")
        drone.send_rc_control(0, -fb_speed, 0, 0)
    elif key == ord("a"):
        mission.manual("MANUAL: LEFT")
        drone.send_rc_control(-lf_speed, 0, 0, 0)
    elif key == ord("d"):
        mission.manual("MANUAL: RIGHT")
        drone.send_rc_control(lf_speed, 0, 0, 0)
    elif key == ord("x"):
        mission.manual("MANUAL: UP")
        drone.send_rc_control(0, 0, ud_speed, 0)
    elif key == ord("z"):
        mission.manual("MANUAL: DOWN")
        drone.send_rc_control(0, 0, -ud_speed, 0)
    elif key == ord("c"):
        mission.manual("MANUAL: CLOCKWISE")
        drone.send_rc_control(0, 0, 0, degree)
    elif key == ord("v"):
        mission.manual("MANUAL: COUNTERCLOCKWISE")
        drone.send_rc_control(0, 0, 0, -degree)
    elif key == ord("5"):
        print("Height:", drone.get_height())
    elif key == ord("6"):
        print("Battery:", drone.get_battery())
    elif key in (ord("i"), ord("l"), ord("k"), ord("j")):
        mission.follower.pending_choice = {
            ord("i"): "up", ord("l"): "right", ord("k"): "down", ord("j"): "left",
        }[key]
    return key in (27, ord("q"))


def draw_overlay(frame, view, markers, mission, command, flight, threshold):
    canvas = frame.copy()
    for marker in markers:
        cv2.polylines(canvas, [marker.corners.astype(np.int32)], True, (255, 180, 0), 2)
        cv2.putText(canvas, "ID %d" % marker.marker_id,
                    tuple(marker.corners[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 0), 2)
    x0, y0, side = view.roi
    edges = np.linspace(0, side, 4, dtype=int)
    for row in range(3):
        for col in range(3):
            color = (0, 220, 0) if view.active[row, col] else (130, 130, 130)
            p = (x0 + edges[col], y0 + edges[row])
            q = (x0 + edges[col + 1], y0 + edges[row + 1])
            cv2.rectangle(canvas, p, q, color, 1)
            text = "%d: %.1f%%" % (row * 3 + col + 1, view.ratios[row, col] * 100)
            cv2.putText(canvas, text, (p[0] + 4, p[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1)
    center = (canvas.shape[1] // 2, canvas.shape[0] // 2)
    cv2.drawMarker(canvas, center, (0, 255, 255), cv2.MARKER_CROSS, 15, 1)
    if mission.follower.target is not None:
        target = mission.follower.target.astype(int) + np.array([x0, y0])
        cv2.arrowedLine(canvas, center, tuple(target), (0, 140, 255), 2)
    status = [
        "%s / S%d %s / ID %d / %s" % (mission.args.course, mission.current_state, mission.mode, mission.marker_id,
                                    "BUSY" if flight.busy else ("AIR" if flight.airborne else "GROUND")),
        mission.message,
        "RC LR/FB/UD/YAW: %s | threshold %d" % (command.values(), threshold),
        "End armed: %s | junctions: %d | next: %s" % (
            mission.end_armed, mission.follower.route_index, mission.follower.pending_choice or "policy"),
        "1 takeoff 2 land 3 stop | r reset b previous n next | WASD/XZ/CV",
    ]
    for index, text in enumerate(status):
        # 狀態放在上緣，操作提示放下緣，避免遮住九宮格最上排比例。
        y = 20 + index * 21 if index < 3 else canvas.shape[0] - 32 + (index - 3) * 21
        cv2.putText(canvas, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (0, 0, 0), 3)
        cv2.putText(canvas, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (0, 255, 255), 1)
    return canvas


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--course", choices=COURSE_IDS, default="rectangle")
    parser.add_argument("--direction", choices=DIRECTIONS, default="right")
    parser.add_argument("--junction", choices=("straight", "up", "right", "down", "left"), default="straight")
    parser.add_argument("--route", default="", help="各路口的絕對方向，例如 right,up,left")
    parser.add_argument("--source", choices=("tello", "webcam"), default="tello")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--threshold", type=int, default=65)
    parser.add_argument("--cell-ratio", type=float, default=0.012)
    parser.add_argument("--roi-fraction", type=float, default=0.72)
    parser.add_argument("--min-area", type=int, default=60)
    parser.add_argument("--min-width", type=float, default=3.0)
    parser.add_argument("--max-width", type=float, default=45.0)
    parser.add_argument("--lookahead", type=int, default=22)
    parser.add_argument("--speed", type=float, default=12)
    parser.add_argument("--turn-speed", type=float, default=8)
    parser.add_argument("--center-kp", type=float, default=0.12)
    parser.add_argument("--max-rc", type=int, default=22)
    parser.add_argument("--slew", type=float, default=45, help="正常移動每秒可變化的 RC 幅度")
    parser.add_argument("--marker-width", type=float, default=100)
    parser.add_argument("--align-depth", action="store_true")
    parser.add_argument("--confirm-seconds", type=float, default=0.6)
    parser.add_argument("--start-absent", type=float, default=1.0)
    parser.add_argument("--min-follow-seconds", type=float, default=8.0)
    parser.add_argument("--align-timeout", type=float, default=20.0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    args.route = [part.strip() for part in args.route.split(",") if part.strip()]
    if any(part not in DIRECTIONS and part != "straight" for part in args.route):
        parser.error("--route 各項須為方向名稱或 straight")
    for name in ("cell_ratio", "roi_fraction", "min_width", "max_width", "speed", "turn_speed",
                 "center_kp", "slew", "marker_width", "confirm_seconds", "start_absent",
                 "min_follow_seconds", "align_timeout"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error("--%s 須為有限正數" % name.replace("_", "-"))
    if not (0 <= args.threshold <= 255 and 0 < args.cell_ratio < 0.5 and 0.3 <= args.roi_fraction <= 0.95):
        parser.error("threshold: 0..255; cell-ratio: 0..0.5; roi-fraction: 0.3..0.95")
    if (args.width < 240 or args.min_area < 1 or args.lookahead < 4 or args.camera_index < 0 or
            not 1 <= args.max_rc <= 100 or
            args.min_width >= args.max_width or args.turn_speed > args.speed or args.speed > args.max_rc):
        parser.error("檢查解析度、線寬、前瞻距離與 RC 範圍；turn-speed <= speed <= max-rc")
    return args


def run(args):
    vision = Vision(args)
    mission = Mission(args)
    drone, cap, frame_read = None, None, None
    flight = Flight()
    try:
        if args.video is None and args.source == "tello":
            from djitellopy import Tello
            drone = Tello()
            drone.connect()
            flight.drone = drone
            print("Battery:", drone.get_battery())
            drone.streamon()
            frame_read = drone.get_frame_read(with_queue=False)
        else:
            cap = cv2.VideoCapture(str(args.video) if args.video else args.camera_index)
            if not cap.isOpened():
                raise RuntimeError("無法開啟影片／電腦相機")
            print("PREVIEW ONLY: no drone connected; press 1 to simulate takeoff")
        cv2.namedWindow(WINDOW)
        cv2.namedWindow(MASK_WINDOW)
        cv2.createTrackbar("Black threshold", MASK_WINDOW, args.threshold, 255, lambda value: None)
        cv2.createTrackbar("Cell ratio x1000", MASK_WINDOW, round(args.cell_ratio * 1000), 300, lambda value: None)
        raw_previous, frame, view = None, None, None
        markers, auto_command = [], ZERO
        last_fresh = time.monotonic()
        opened_at, last_send = last_fresh, 0.0
        threshold = args.threshold
        while True:
            now = time.monotonic()
            if frame_read is not None:
                raw = frame_read.frame
                fresh = raw is not None and raw is not raw_previous
                if fresh:
                    raw_previous = raw
                    # DJITelloPy 2.5 以 PyAV/PIL 產生 RGB；OpenCV 視窗使用 BGR。
                    incoming = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
            else:
                fresh, incoming = cap.read()
                if not fresh and args.video:
                    break
            if fresh:
                last_fresh = now
                h, w = incoming.shape[:2]
                frame = cv2.resize(incoming, (args.width, round(h * args.width / w)))
                threshold = cv2.getTrackbarPos("Black threshold", MASK_WINDOW)
                ratio = max(1, cv2.getTrackbarPos("Cell ratio x1000", MASK_WINDOW)) / 1000
                markers = vision.markers(frame)
                view = vision.line(frame, markers, threshold, ratio)
            # 所有模式每個迴圈都讀鍵盤。自動計算在按鍵之後，避免覆蓋手動接管。
            key = cv2.waitKey(1) & 0xFF
            old_mode = mission.mode
            if keyboard(flight, key, mission, now):
                break
            if mission.mode != old_mode:
                auto_command = ZERO
            if flight.error:
                flight.manual_command = ZERO
                mission.manual(flight.error)
                auto_command = ZERO
            if fresh and view is not None and flight.airborne and not flight.busy:
                auto_command = mission.update(view, markers, frame.shape, now)
                if mission.land_requested:
                    flight.manual_command = ZERO
                    auto_command = ZERO
                    mission.land_requested = False
                    flight.land()
            stale = now - last_fresh > 0.5
            if stale:
                auto_command = ZERO
                if mission.mode not in ("MANUAL", "DONE"):
                    flight.manual_command = ZERO
                    mission.manual("VIDEO STALE: MANUAL")
            command = flight.manual_command if mission.mode == "MANUAL" else auto_command
            if flight.busy or not flight.airborne:
                command = ZERO
            # 約 20 Hz 發送；視覺只在新影格上更新，避免重複舊量測。
            if now - last_send >= 0.05:
                flight.send(command)
                last_send = now
            if frame is not None:
                cv2.imshow(WINDOW, draw_overlay(frame, view, markers, mission, command, flight, threshold))
                debug = cv2.cvtColor(view.selected, cv2.COLOR_GRAY2BGR)
                debug[view.skeleton > 0] = (0, 0, 255)
                cv2.imshow(MASK_WINDOW, debug)
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            elif now - opened_at > 10:
                raise RuntimeError("10 秒內沒有收到影像")
            if flight.busy:
                mission.follower.stop()
    except KeyboardInterrupt:
        pass
    finally:
        flight.send(ZERO)
        flight.close()
        if cap is not None:
            cap.release()
        if drone is not None:
            # 起降工作結束後才釋放串流與連線。
            drone.end()
        cv2.destroyAllWindows()


def self_test():
    """使用真實 OpenCV 處理合成影像，不連接 Tello，不開視窗。"""
    args = parse_args([])
    vision = Vision(args)
    def picture(segments):
        frame = np.full((480, 640, 3), 240, np.uint8)
        for start, end in segments:
            cv2.line(frame, start, end, (0, 0, 0), 12)
        return frame
    horizontal = picture([((0, 240), (639, 240))])
    view = vision.line(horizontal, [], args.threshold, args.cell_ratio)
    assert view.active[1].all() and not view.active[0].any()
    follower = LineFollower(args)
    command = follower.update(view, 0)
    assert command.lr > 0 and command.fb == command.yaw == 0
    # 僅剩向左的來時路時，不允許反向追線。
    back_path = np.asarray([[172 - step, 172] for step in range(30)], dtype=float)
    back_view = LineView(view.mask, view.selected, view.skeleton, view.active,
                         view.ratios, view.roi, np.array([172., 172.]),
                         [back_path], float("inf"))
    assert LineFollower(args).update(back_view, 0) == ZERO
    args.direction = "up"
    vertical = vision.line(picture([((320, 0), (320, 479))]), [], args.threshold, args.cell_ratio)
    command = LineFollower(args).update(vertical, 0)
    assert command.ud > 0 and command.lr == 0
    args.direction = "up-right"
    diagonal = vision.line(picture([((80, 479), (560, 0))]), [], args.threshold, args.cell_ratio)
    command = LineFollower(args).update(diagonal, 0)
    assert command.lr > 0 and command.ud > 0
    args.direction, args.junction = "up", "right"
    tee = vision.line(picture([((0, 240), (639, 240)), ((320, 240), (320, 479))]),
                      [], args.threshold, args.cell_ratio)
    follower = LineFollower(args)
    for index in range(5):
        command = follower.update(tee, index * 0.05)
    assert command.lr > 0 and follower.route_index == 1
    blank = vision.line(picture([]), [], args.threshold, args.cell_ratio)
    assert follower.update(blank, 1) == ZERO
    args.direction = "right"
    corner = vision.line(picture([((0, 240), (320, 240)), ((320, 240), (320, 0))]),
                         [], args.threshold, args.cell_ratio)
    assert LineFollower(args).update(corner, 0).ud > 0
    thin = vision.line(picture([((0, 100), (639, 100))]), [], args.threshold, args.cell_ratio)
    assert thin.anchor is None    # 離中心太遠，不自行飛去追不相干的線
    mission = Mission(args)
    marker = Marker(2, np.array([320., 240.]), 100.,
                    np.array([[270, 190], [370, 190], [370, 290], [270, 290]], np.float32))
    mission.start(0)
    mission.update(view, [marker], horizontal.shape, 0)
    mission.update(view, [marker], horizontal.shape, 0.7)
    assert mission.mode == "FOLLOW" and not mission.land_requested
    mission.update(view, [marker], horizontal.shape, 10)
    assert not mission.end_armed and not mission.land_requested  # 一直看到起點不算終點
    mission.update(view, [], horizontal.shape, 11)
    mission.update(view, [], horizontal.shape, 12.1)
    assert mission.end_armed
    mission.update(view, [marker], horizontal.shape, 13)
    mission.update(view, [], horizontal.shape, 13.3)
    assert mission.confirm_since is None and not mission.land_requested
    mission.update(view, [marker], horizontal.shape, 14)
    mission.update(view, [marker], horizontal.shape, 14.7)
    assert mission.land_requested and mission.mode == "DONE"
    args.course = "triangle"
    assert Mission(args).marker_id == 4
    for marker_id in (2, 4):
        tile = np.zeros((120, 120), dtype=np.uint8)
        if hasattr(cv2.aruco, "generateImageMarker"):
            tile = cv2.aruco.generateImageMarker(vision.dictionary, marker_id, 120)
        else:
            tile = cv2.aruco.drawMarker(vision.dictionary, marker_id, 120)
        image = np.full((480, 640, 3), 255, np.uint8)
        image[180:300, 260:380] = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
        assert [m.marker_id for m in vision.markers(image)] == [marker_id]
    wrong_id = Marker(4, marker.center, marker.width, marker.corners)
    options = parse_args(["--course", "rectangle"])
    wrong_mission = Mission(options)
    wrong_mission.start(0)
    wrong_mission.update(view, [wrong_id], horizontal.shape, 0)
    wrong_mission.update(view, [wrong_id], horizontal.shape, 1)
    assert wrong_mission.mode == "ALIGN_START" and not wrong_mission.saw_start
    flight = Flight()
    try:
        flight.airborne = True
        mission.start(20, skip_align=True)
        keyboard(flight, ord("d"), mission, 20)
        assert mission.mode == "MANUAL" and flight.manual_command.lr == 45
        keyboard(flight, ord("3"), mission, 20.4)
        assert flight.manual_command == ZERO
    finally:
        flight.close()
    # 簡化的閉迴路影像模擬：相機移動後重新投影整條賽道，檢查能否繞過
    # 每個角而非只測單張圖。這不是 Tello 動力學或通訊延遲的模擬。
    courses = [
        ("rectangle", "right", [(0, 0), (260, 0), (260, -220), (0, -220), (0, 0)]),
        ("triangle", "up-right", [(0, 0), (260, -220), (-80, -220), (0, 0)]),
    ]
    for course, direction, track in courses:
        options = parse_args(["--course", course, "--direction", direction])
        follower = LineFollower(options)
        camera_position = np.zeros(2)
        visited = [False] * (len(track) - 2)
        for step in range(350):
            frame = np.full((480, 640, 3), 240, np.uint8)
            for start, end in zip(track, track[1:]):
                p = np.rint(np.asarray(start) - camera_position + [320, 240]).astype(int)
                q = np.rint(np.asarray(end) - camera_position + [320, 240]).astype(int)
                cv2.line(frame, tuple(p), tuple(q), (0, 0, 0), 12)
            observation = vision.line(frame, [], options.threshold, options.cell_ratio)
            command = follower.update(observation, step * 0.1)
            camera_position += np.array([command.lr, -command.ud]) * 0.4
            for index, corner in enumerate(track[1:-1]):
                visited[index] |= bool(np.linalg.norm(camera_position - corner) < 35)
            if all(visited) and np.linalg.norm(camera_position - track[0]) < 30:
                break
        assert all(visited) and np.linalg.norm(camera_position - track[0]) < 30, course
        print("PASS: %s continuous image simulation (%d steps)" % (course, step + 1))
    print("PASS: 9 cells, horizontal/vertical/diagonal/corner/T, no reverse, line loss,")
    print("      same-ID start/end gating, target IDs 2/4, midterm manual keys and stop.")


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.self_test:
        self_test()
    else:
        run(arguments)
