"""Lab11 牆面循線。從 ID 2 上方的線頭出發，沿連通的黑線到左端 ID 4。

在 uav 環境執行 python lab11/lab11_v1.py。起飛前先正對牆，確認離牆距離。
1 起飛、2 或 Esc 降落退出、3 暫停／繼續、t 地面預覽、r 重找起點。
w/s 前後、a/d 左右、x/z 升降、c/v 偏航，手動介入後按 3 恢復自動。
5 查高度、6 查電量。預覽只顯示計畫值，不送飛行指令。

綠線是本幀排好順序的中心線，白點是線上最近點，紫點是前視目標。
Mask 視窗的 Black 滑桿為 0 時用 Otsu 自動二值化，調高可手動指定灰階門檻。
方向由相鄰影格的線形決定。沒有預設彎數、各段方向或飛行秒數。
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
import time
from typing import Optional

import cv2
import numpy as np


START_ID, FINISH_ID = 2, 4
ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)  # 依現場印的碼調整
BLACK_THRESH = 0             # 0 = 自動，手動時請看 Mask 讓膠帶連續且背景為黑
WORK_HEIGHT = 288            # 以下像素距離都以縮圖計，960x720 -> 384x288
LOOKAHEAD = 20               # 沿中心線量距離，不跨過兩邊的空白找黑點
MATCH_OFFSETS = np.array([-54, -30, -14, 0, 14, 30, 54])
MAX_SHIFT = 25               # 兩幀間允許的線形位移
MAX_OFFSET = 54              # 超過此距離不追附近另一條線
CRUISE_RC, SLOW_RC = 16, 8
ALIGN_RC = 12
MARKER_TOL = 10
CONFIRM_FRAMES = 4
FRAME_TIMEOUT = 0.35
HOVER = (0, 0, 0, 0)


@dataclass
class Marker:
    center: np.ndarray
    size: float


@dataclass
class Plan:
    status: str
    rc: tuple = HOVER
    path: Optional[np.ndarray] = None
    anchor: Optional[np.ndarray] = None
    target: Optional[np.ndarray] = None
    land: bool = False


def read_wall(rgb, threshold=BLACK_THRESH):
    """DJITelloPy 回傳 RGB。先在原圖讀碼並遮掉黑框，再縮小黑線遮罩。"""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    corners, ids, _ = cv2.aruco.detectMarkers(gray, ARUCO)
    scale = WORK_HEIGHT / gray.shape[0]
    small = cv2.resize(gray, (round(gray.shape[1] * scale), WORK_HEIGHT),
                       interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0)
    if threshold == 0:
        otsu, _ = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        threshold = min(otsu, 0.68 * small.mean())
    mask = cv2.threshold(small, threshold, 255, cv2.THRESH_BINARY_INV)[1]
    markers = {}
    if ids is not None:
        for number, quad in zip(ids.ravel(), corners):
            points = quad.reshape(4, 2)
            center = points.mean(axis=0)
            side = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1).mean()
            markers[int(number)] = Marker(center * scale, float(side * scale))
            padded = center + 1.14 * (points - center)
            cv2.fillConvexPoly(mask, np.rint(padded * scale).astype(np.int32), 0)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel), markers


def farthest(seed, pixels, steps):
    """在八連通骨架上廣度搜尋。保留父節點，才能沿線走過銳角。"""
    parent = {seed: None}
    queue = deque([seed])
    while queue:
        current = queue.popleft()
        for step in steps:
            other = current + step
            if other in pixels and other not in parent:
                parent[other] = current
                queue.append(other)
    return current, parent


def centerlines(mask):
    """各連通區各找一條主幹，去掉短毛刺，近似成每像素一點的折線。"""
    if not 0 < cv2.countNonZero(mask) < 0.38 * mask.size:
        return
    # 四周補零，避免 thinning 在畫面邊界保留整排黑像素。
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    skeleton = cv2.ximgproc.thinning(padded, thinningType=cv2.ximgproc.THINNING_GUOHALL)
    w = skeleton.shape[1]
    steps = (-w-1, -w, -w+1, -1, 1, w-1, w, w+1)
    pixels = set(np.flatnonzero(skeleton).tolist())
    while pixels:
        first, component = farthest(next(iter(pixels)), pixels, steps)
        pixels.difference_update(component)
        if len(component) < LOOKAHEAD:
            continue
        last, parent = farthest(first, component, steps)
        chain = []
        while last is not None:
            chain.append((last % w - 1, last // w - 1))
            last = parent[last]
        # 明顯分岔或環路沒有唯一的前進方向。
        if len(component) - len(chain) > max(22, 0.15 * len(chain)):
            continue
        points = cv2.approxPolyDP(np.array(chain, np.float32), 2.0, False).reshape(-1, 2)
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        arc = np.r_[0, np.cumsum(lengths)]
        if arc[-1] >= LOOKAHEAD:
            s = np.arange(0, arc[-1], 1.0)
            yield np.column_stack([np.interp(s, arc, axis) for axis in points.T])


def entry_path(paths, marker):
    """唯一的起步提示是 ID 2 正上方的線頭；方向由線頭往線內。"""
    best, distance = None, float("inf")
    for line in paths:
        for path in (line, line[::-1]):
            dx, dy = path[0] - marker.center
            gap = -dy - marker.size / 2
            if abs(dx) > 0.55 * marker.size or not 0 <= gap <= marker.size * 0.8:
                continue
            if path[min(12, len(path)-1), 1] > path[0, 1] - 5:
                continue
            if np.hypot(dx, gap) < distance:
                best, distance = path, np.hypot(dx, gap)
    return best


def signature(path, index):
    return path[np.clip(index + MATCH_OFFSETS, 0, len(path)-1)]


def match_path(paths, previous, center):
    """比對上一幀錨點前後的線形，分辨回頭彎的兩邊，即使兩邊方向相反。"""
    best, best_cost = None, float("inf")
    old_anchor = previous[len(previous)//2]
    for line in paths:
        for path in (line, line[::-1]):
            indices = np.flatnonzero(np.linalg.norm(path - old_anchor, axis=1) <= MAX_SHIFT)
            if not len(indices):
                continue
            samples = signature(path, indices[:, None])
            # 比較相對形狀，容許整條線隨相機移動；絕對位置則防止跳線。
            shift = path[indices] - old_anchor
            error = np.linalg.norm(samples - previous - shift[:, None, :], axis=2).mean(axis=1)
            cost = error + 0.35 * np.linalg.norm(shift, axis=1)
            j = int(cost.argmin())
            if error[j] > 12 or cost[j] >= best_cost:
                continue
            # 先找同一個位置，再局部投影畫面中心，不能跳到遠處折回來的線。
            i = indices[j]
            lo, hi = max(0, i - MAX_SHIFT), i + 2 * LOOKAHEAD + 1
            distances = np.linalg.norm(path[lo:hi] - center, axis=1)
            idx = lo + int(distances.argmin())
            if distances.min() <= MAX_OFFSET or (idx == 0 and distances.min() <= 80):
                best, best_cost = (path, idx), cost[j]
    return best


def at_finish(path, index, marker):
    """只接受 ID 4 在前方線尾左側，且已沿最後一段向左接近線尾的情形。"""
    if marker is None or len(path) - 1 - index > 2 * LOOKAHEAD:
        return False
    dx, dy = path[-1] - marker.center
    if not 0.42 * marker.size <= dx <= 1.35 * marker.size or abs(dy) > 0.55 * marker.size:
        return False
    # 包含錨點後方少許線段，以便即將抵達線尾時仍可判定方向。
    tail = path[max(0, index - 12):]
    return (tail[0, 0] - tail[-1, 0] > 0.88 * (len(tail) - 1)
            and np.ptp(tail[:, 1]) < max(10, 0.25 * len(tail)))


def steer(delta, limit):
    """影像向下為正，Tello 升降向上為正。自動控制不前後移動。"""
    length = np.linalg.norm(delta)
    velocity = delta * min(0.75, limit / max(1, length))
    return (int(round(velocity[0])), 0, int(round(-velocity[1])), 0)


def follow(path, index, center):
    """純追蹤控制。彎道的弦長比弧長短，提早減速並縮短前視距離。"""
    anchor = path[index]
    remaining = len(path) - 1 - index
    if remaining < 6:
        return Plan("LINE END - HOVER", path=path, anchor=anchor)
    offset = np.linalg.norm(anchor - center)
    ahead = min(3 * LOOKAHEAD, remaining)
    bend = np.linalg.norm(path[index + ahead] - anchor) < 0.93 * ahead
    reach = LOOKAHEAD // 2 if bend else LOOKAHEAD
    target = path[index + min(reach, remaining)]
    if offset > LOOKAHEAD:
        target = anchor
    slow = bend or offset > LOOKAHEAD / 2 or remaining < 2 * LOOKAHEAD
    rc = steer(target - center, SLOW_RC if slow else CRUISE_RC)
    return Plan("TRACE SLOW" if slow else "TRACE", rc, path, anchor, target)


class Follower:
    """只記錄局部線形和起終點確認，不記錄目前是第幾條邊。"""

    def __init__(self):
        self.previous = None
        self.docking = False
        self.done = False
        self.interrupt()

    def interrupt(self):
        self.start_hits = self.end_hits = self.center_hits = 0

    def update(self, mask, markers):
        """每張新影格呼叫一次。掉線時保留上次線形，但不沿用速度。"""
        center = np.array([mask.shape[1] / 2, mask.shape[0] / 2])
        finish = markers.get(FINISH_ID)
        if self.done:
            return Plan("DONE")
        if self.docking:
            if finish is None:
                self.center_hits = 0
                return Plan("LOST ID4 - HOVER")
            delta = finish.center - center
            if np.linalg.norm(delta) > MARKER_TOL:
                self.center_hits = 0
                return Plan("ALIGN ID4", steer(delta, ALIGN_RC), target=finish.center)
            self.center_hits += 1
            self.done = self.center_hits >= CONFIRM_FRAMES
            return Plan("LAND" if self.done else "HOLD ID4", land=self.done)

        if self.previous is None:
            start = markers.get(START_ID)
            if start is None:
                self.start_hits = 0
                return Plan("WAIT ID2")
            delta = start.center - center
            if np.linalg.norm(delta) > MARKER_TOL:
                self.start_hits = 0
                return Plan("ALIGN ID2", steer(delta, ALIGN_RC), target=start.center)
            path = entry_path(centerlines(mask), start)
            if path is None:
                self.start_hits = 0
                return Plan("NO LINE ABOVE ID2 - HOVER")
            self.start_hits += 1
            if self.start_hits < CONFIRM_FRAMES:
                return Plan("HOLD ID2", path=path)
            index = 0
        else:
            match = match_path(centerlines(mask), self.previous, center)
            if match is None:
                self.end_hits = 0
                return Plan("LOST LINE - HOVER")
            path, index = match

        self.previous = signature(path, index)
        if at_finish(path, index, finish):
            self.end_hits += 1
            if self.end_hits >= CONFIRM_FRAMES:
                self.docking = True
                return Plan("ID4 CONFIRMED", path=path, anchor=path[index])
        else:
            self.end_hits = 0
        return follow(path, index, center)


MANUAL = {
    ord("a"): (-18, 0, 0, 0), ord("d"): (18, 0, 0, 0),
    ord("w"): (0, 14, 0, 0), ord("s"): (0, -14, 0, 0),
    ord("x"): (0, 0, 18, 0), ord("z"): (0, 0, -18, 0),
    ord("c"): (0, 0, 0, 18), ord("v"): (0, 0, 0, -18),
}
WINDOW = "Lab11 - Wall Trace"


def display(rgb, mask, markers, mode, plan, rc):
    view = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = view.shape[:2]
    scale = h / WORK_HEIGHT
    center = (w // 2, h // 2)

    def pixel(p):
        return tuple(np.rint(p * scale).astype(int))

    for number, marker in markers.items():
        cv2.putText(view, f"ID {number}", pixel(marker.center), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 215, 255), 2)
    if plan.path is not None:
        cv2.polylines(view, [np.rint(plan.path * scale).astype(np.int32)],
                      False, (25, 225, 55), 3)
    if plan.anchor is not None:
        cv2.circle(view, pixel(plan.anchor), 5, (255, 255, 255), -1)
    if plan.target is not None:
        cv2.circle(view, pixel(plan.target), 7, (255, 0, 255), 2)
    cv2.drawMarker(view, center, (0, 145, 255), cv2.MARKER_CROSS, 24, 2)
    lr, fb, ud, yaw = rc
    if lr or ud:
        tip = (center[0] + 5 * lr, center[1] - 5 * ud)
        cv2.arrowedLine(view, center, tip, (255, 215, 0), 3, tipLength=0.25)
    cv2.rectangle(view, (0, 0), (w, 60), (20, 20, 20), -1)
    for y, text in [(23, f"{mode} | {plan.status}"),
                    (49, f"LR {lr:+d}   FB {fb:+d}   UD {ud:+d}   YAW {yaw:+d}")]:
        cv2.putText(view, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 2)
    cv2.imshow(WINDOW, view)
    cv2.imshow("Mask", mask)


def control_loop(drone, worker):
    reader = drone.get_frame_read()
    cv2.namedWindow(WINDOW)
    cv2.namedWindow("Mask")
    cv2.createTrackbar("Black", "Mask", BLACK_THRESH, 255, lambda _: None)
    print("[1] 起飛  [t] 地面預覽  [3] 暫停/繼續  [r] 重找 ID2  [2/Esc] 降落退出")
    follower = Follower()
    preview = paused = False
    takeoff = previous_frame = None
    manual_rc, manual_until = HOVER, 0.0
    last_frame = last_stop = 0.0
    wall_yaw = None

    while True:
        key = cv2.waitKey(5) & 0xFF
        now = time.monotonic()
        if key in (27, ord("2")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return
        if takeoff is not None and takeoff.done():
            takeoff.result()
            takeoff = None
            wall_yaw = drone.get_yaw()
            # 起飛前的最後一幀不能拿來確認起點。
            previous_frame = reader.frame
            last_frame = now

        flying = drone.is_flying and takeoff is None
        if key == ord("1") and not (preview or flying or takeoff):
            if previous_frame is not None and now - last_frame < FRAME_TIMEOUT:
                follower, paused = Follower(), False
                takeoff = worker.submit(drone.takeoff)
            else:
                print("尚無即時影像，無法起飛。")
        elif key == ord("t") and not flying and takeoff is None:
            preview, paused, follower = not preview, False, Follower()
        elif key == ord("3") and (flying or preview):
            paused, manual_until = not paused, 0.0
            follower.interrupt()
            if flying:
                drone.send_rc_control(*HOVER)
                wall_yaw = drone.get_yaw()
        elif key == ord("r") and (flying or preview):
            follower, manual_until = Follower(), 0.0
            if flying:
                drone.send_rc_control(*HOVER)
        elif key in MANUAL and flying:
            paused = True
            follower.interrupt()
            manual_rc, manual_until = MANUAL[key], now + 0.18
        elif key == ord("5"):
            print(f"高度 {drone.get_height()} cm")
        elif key == ord("6"):
            print(f"電量 {drone.get_battery()}%")

        # SDK 每解碼一幀才換掉陣列。重複讀取不可累加起終點的確認次數。
        rgb = reader.frame
        if rgb is None or rgb is previous_frame:
            if now - last_frame >= FRAME_TIMEOUT and now - last_stop >= 0.1:
                last_stop, manual_until = now, 0.0
                follower.interrupt()
                if flying:
                    drone.send_rc_control(*HOVER)
                if previous_frame is not None:
                    warning = cv2.cvtColor(previous_frame, cv2.COLOR_RGB2BGR)
                    cv2.putText(warning, "VIDEO LOST - HOVER", (18, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                    cv2.imshow(WINDOW, warning)
            continue

        previous_frame, last_frame = rgb, now
        mask, markers = read_wall(rgb, cv2.getTrackbarPos("Black", "Mask"))
        mode = "PREVIEW" if preview else ("FLY" if flying else "GROUND")
        if takeoff is not None:
            plan = Plan("TAKING OFF")
        elif not flying and not preview:
            plan = Plan("1: TAKEOFF   T: PREVIEW")
        elif paused:
            plan = (Plan("MANUAL", manual_rc) if now < manual_until
                    else Plan("PAUSED - 3 TO RESUME"))
        else:
            plan = follower.update(mask, markers)

        rc = plan.rc
        if flying:
            if plan.land:
                print("已對準 ID 4，降落。")
                return
            if not paused and rc != HOVER:
                yaw_error = (wall_yaw - drone.get_yaw() + 180) % 360 - 180
                rc = (*rc[:3], int(np.clip(yaw_error, -12, 12)))
            if time.monotonic() - last_frame >= FRAME_TIMEOUT:
                rc = HOVER
                follower.interrupt()
            drone.send_rc_control(*rc)
        display(rgb, mask, markers, mode, plan, rc)


def main():
    from djitellopy import Tello

    logging.getLogger("djitellopy").setLevel(logging.WARNING)
    drone = Tello()
    try:
        drone.connect()
        print(f"Tello 已連線，電量 {drone.get_battery()}%")
        drone.streamon()
        # 起飛期間仍處理按鍵；若這時要求退出，先等起飛回覆再降落。
        with ThreadPoolExecutor(max_workers=1) as worker:
            control_loop(drone, worker)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if drone.is_flying:
                drone.send_rc_control(*HOVER)
                drone.land()
        finally:
            drone.end()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
