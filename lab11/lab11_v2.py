"""Lab11 v2。在期末賽道的膠帶上，從右下 ID 2 上行，沿 Lab11 路徑到左端 ID 4。

在 uav 環境執行 python lab11/lab11_v2.py。起飛前先正對牆，確認離牆距離。
1 起飛、2 或 Esc 降落退出、3 暫停／繼續、t 地面預覽、r 重找起點。
w/s 前後、a/d 左右、x/z 升降、c/v 偏航，手動介入後按 3 恢復自動。
5 查高度、6 查電量。預覽只顯示計畫值，不送飛行指令。

綠線為選定路徑，黃圈為分岔點，白點為線上最近點，紫點為前視目標。
Mask 顯示二值化後的膠帶。Black 為 0 時用 Otsu 自動選門檻，其他值為手動門檻。
Kp、Ki 的滑桿讀值除以 100，Kd 除以 1000。預設先用 PD，調參時看主畫面數值。
只有三岔點會比對出口方向；普通彎道和鋸齒線依當下中心線追蹤，不計轉彎次數。
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import permutations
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
CRUISE_RC, SLOW_RC = 14, 7
LINE_KP, LINE_KI, LINE_KD = 0.48, 0.0, 0.035   # 以縮圖 px 和秒計，現場再調
CORRECTION_LIMIT = 11       # 線法向的最大 RC
SPUR_LENGTH = 12            # 忽略細線化在彎角產生的短末梢
ARM_PROBE = 28              # 沿三岔點的各臂取樣，量出口角度
FORK_DISTANCE = 36          # 接近岔點後先確認出口，通過後才解除鎖定
FORK_FRAMES = 3
FORK_TOLERANCE = 26.0       # 每條臂的容許角差（度）
ALIGN_RC = 12
MARKER_TOL = 10
CONFIRM_FRAMES = 4
FRAME_TIMEOUT = 0.35
HOVER = (0, 0, 0, 0)

# 影像座標右 0°、下 90°、左 180°、上 -90°。三個數字都是「從岔點向外看」
# 的角度，依序為來路、選用出口、不選的支線。只比對眼前形狀，順序無意義。
FORK_ARMS = {
    "BASE -> LEFT": (-90, 180, 0),          # 向下到中央底部，左轉
    "RIGHT -> UP-LEFT": (0, -125, 180),     # 沿底線向左，取左上斜線
    "LEFT -> STRAIGHT": (0, 180, -50),      # 繼續向左，略過右上斜線
    "PEAK -> DOWN": (40, 90, 135),          # 從右下到頂，取中央垂直線
}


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
    junction: Optional[np.ndarray] = None
    cross_error: float = 0.0
    correction: float = 0.0


@dataclass
class Track:
    points: np.ndarray
    forks: list                 # (路徑索引, 出口名稱)
    blocked_start: bool = False
    blocked_end: bool = False


def read_wall(rgb, threshold=BLACK_THRESH):
    """原始 RGB 讀碼，灰階縮圖做反向二值化、遮掉 ArUco，再去雜訊、補小洞。"""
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


def skeleton_edges(mask):
    """將骨架拆成端點／岔點間的線段。正負編號代表同一段的兩種走向。"""
    edges, arms = {}, defaultdict(list)
    if not 0 < cv2.countNonZero(mask) < 0.38 * mask.size:
        return edges, arms
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    sk = cv2.ximgproc.thinning(padded, thinningType=cv2.ximgproc.THINNING_GUOHALL)
    w = sk.shape[1]
    pixels = set(np.flatnonzero(sk).tolist())
    neighbors = {}
    for p in pixels:
        adjacent = [p + d for d in (-1, 1, -w, w) if p + d in pixels]
        # 直角的三個像素不可額外以對角線相連，否則會形成假的三岔點。
        for dx, dy in ((-1, -w), (1, -w), (-1, w), (1, w)):
            if p + dx + dy in pixels and p + dx not in pixels and p + dy not in pixels:
                adjacent.append(p + dx + dy)
        neighbors[p] = adjacent

    # 同一粗膠帶路口有時產生數個緊鄰的分岔像素，將它們視作同一節點。
    nodes = [p for p in pixels if len(neighbors[p]) != 2]
    hubs = np.zeros_like(sk)
    for p in nodes:
        if len(neighbors[p]) >= 3:
            hubs.flat[p] = 255
    _, labels = cv2.connectedComponents(cv2.dilate(hubs, np.ones((7, 7), np.uint8)))
    node = {p: int(labels.flat[p]) if hubs.flat[p] else -p for p in nodes}
    seen = set()
    for start in nodes:
        for nxt in neighbors[start]:
            if (start, nxt) in seen:
                continue
            chain = [start, nxt]
            while chain[-1] not in node:
                a, b = neighbors[chain[-1]]
                chain.append(b if a == chain[-2] else a)
            end = chain[-1]
            seen.add((end, chain[-2]))
            src, dst = node[start], node[end]
            if src == dst and len(chain) < SPUR_LENGTH:
                continue
            if len(chain) < SPUR_LENGTH and (src < 0 or dst < 0):
                continue
            key = len(edges) // 2 + 1
            line = np.array([(p % w - 1, p // w - 1) for p in chain], np.float32)
            edges[key], edges[-key] = line, line[::-1]
            arms[src].append(key)
            arms[dst].append(-key)
    return edges, arms


def choose_fork(edges, arms):
    """用三條實測出射角辨別路口。角度不足或兩種解讀太相似時不猜。"""
    if len(arms) != 3:
        return None
    angles = {}
    for arm in arms:
        line = edges[arm]
        delta = line[min(ARM_PROBE, len(line)-1)] - line[0]
        if np.linalg.norm(delta) < SPUR_LENGTH - 2:
            return None
        angles[arm] = np.degrees(np.arctan2(delta[1], delta[0]))

    candidates = []
    for order in permutations(arms):
        observed = np.array([angles[k] for k in order])
        for name, expected in FORK_ARMS.items():
            diff = np.abs((observed - expected + 180) % 360 - 180)
            if diff.max() <= FORK_TOLERANCE:
                candidates.append((float(np.linalg.norm(diff)), name, order))
    candidates.sort()
    if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 5):
        return None
    _, name, (entry, exit_arm, unused) = candidates[0]
    return name, entry, exit_arm, unused


def resample(line):
    """平滑細線化的像素鋸齒，重新取樣成沿膠帶每約一像素一點。"""
    points = cv2.approxPolyDP(line, 1.6, False).reshape(-1, 2)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc = np.r_[0, np.cumsum(lengths)]
    s = np.linspace(0, arc[-1], max(2, round(float(arc[-1])) + 1))
    return np.column_stack([np.interp(s, arc, axis) for axis in points.T])


def centerlines(mask):
    """只接上允許的進出臂。保留正常轉角，遇到未知路口就截斷，不取全圖最長路徑。"""
    edges, nodes = skeleton_edges(mask)
    links, decisions = {}, {}
    rejected, blocked = set(), set()
    for node, arms in nodes.items():
        if node < 0:  # 自然線尾或畫面邊界
            continue
        # 合併路口內部相隔幾個像素的線端，避免沿線取樣時跳躍。
        joint = np.mean([edges[arm][0] for arm in arms], axis=0)
        for arm in arms:
            edges[arm][0] = joint
        if len(arms) == 2:  # 去掉短毛刺後剩普通彎道
            a, b = arms
            links[-a], links[-b] = b, a
            continue
        choice = choose_fork(edges, arms)
        if choice is None:
            blocked.update(-arm for arm in arms)
            continue
        name, entry, exit_arm, unused = choice
        # arm 一律從路口往外，所以沿來路進入的編號是 -entry。
        links[-entry] = exit_arm
        decisions[-entry] = name
        rejected.update((entry, -exit_arm, unused, -unused))

    # 從沒有前驅的有向邊起步。無岔點時自然產生正、反兩條候選，
    # 由 ID 2 或前一幀決定方向；有岔點時只允許符合來路的走向。
    starts = set(edges) - set(links.values()) - rejected
    for edge in starts:
        parts, forks, visited = [], [], set()
        count = 0
        blocked_start = -edge in blocked
        while edge not in visited and edge not in rejected:
            visited.add(edge)
            part = resample(edges[edge])
            if parts:
                part = part[1:]
            parts.append(part)
            count += len(part)
            if edge in decisions:
                forks.append((count - 1, decisions[edge]))
            if edge not in links:
                if count >= LOOKAHEAD:
                    yield Track(np.vstack(parts), forks, blocked_start, edge in blocked)
                break
            edge = links[edge]


def entry_path(tracks, marker):
    """從 ID 2 正上方的線頭往上，不能從岔點中途起步。"""
    best, distance = None, float("inf")
    for track in tracks:
        path = track.points
        dx, dy = path[0] - marker.center
        gap = -dy - marker.size / 2
        if track.blocked_start or abs(dx) > 0.55 * marker.size or not 0 <= gap <= marker.size * 0.8:
            continue
        if path[min(12, len(path)-1), 1] > path[0, 1] - 5:
            continue
        if np.hypot(dx, gap) < distance:
            best, distance = track, np.hypot(dx, gap)
    return best


def signature(path, index):
    return path[np.clip(index + MATCH_OFFSETS, 0, len(path)-1)]


def match_path(tracks, previous, center):
    """比對上一幀錨點前後的線形，分辨回頭彎的兩邊。不可反轉已選定的岔路。"""
    best, best_cost = None, float("inf")
    old_anchor = previous[len(previous)//2]
    for track in tracks:
        path = track.points
        indices = np.flatnonzero(np.linalg.norm(path - old_anchor, axis=1) <= MAX_SHIFT)
        if not len(indices):
            continue
        samples = signature(path, indices[:, None])
        shift = path[indices] - old_anchor
        error = np.linalg.norm(samples - previous - shift[:, None, :], axis=2).mean(axis=1)
        cost = error + 0.35 * np.linalg.norm(shift, axis=1)
        j = int(cost.argmin())
        if error[j] > 12 or cost[j] >= best_cost:
            continue
        # 先找同一個位置，再局部投影畫面中心，避免跳到遠處折回來的線。
        i = indices[j]
        lo, hi = max(0, i - MAX_SHIFT), i + 2 * LOOKAHEAD + 1
        distances = np.linalg.norm(path[lo:hi] - center, axis=1)
        idx = lo + int(distances.argmin())
        if distances.min() <= MAX_OFFSET or (idx == 0 and distances.min() <= 80):
            best, best_cost = (track, idx), cost[j]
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


class CrossTrackPID:
    """只修正線法向誤差。導數做低通濾波，積分有上限並避免飽和時繼續累積。"""

    def __init__(self):
        self.gains = (LINE_KP, LINE_KI, LINE_KD)
        self.reset()

    def reset(self):
        self.last_time = None
        self.last_normal = None
        self.last_error = self.integral = self.rate = 0.0

    def update(self, error, normal, now):
        kp, ki, kd = self.gains
        if self.last_time is not None:
            dt = now - self.last_time
            # 大角度轉向後，前一條線的誤差和新線不再是同一個方向。
            if not 0 < dt < FRAME_TIMEOUT or np.dot(self.last_normal, normal) < 0.75:
                self.reset()
            else:
                rate = (error - self.last_error) / max(dt, 0.01)
                self.rate += dt / (0.10 + dt) * (rate - self.rate)
                if ki > 0:
                    candidate = np.clip(self.integral + error * dt, -40, 40)
                    output = kp * error + ki * candidate + kd * self.rate
                    if abs(output) <= CORRECTION_LIMIT or output * error < 0:
                        self.integral = candidate
        self.last_time, self.last_error, self.last_normal = now, error, normal
        output = kp * error + ki * self.integral + kd * self.rate
        return float(np.clip(output, -CORRECTION_LIMIT, CORRECTION_LIMIT))


def follow(path, index, center, pid, near_fork):
    """沿前視方向推進，法向用 PID 置中。急彎縮短前視距離，避免跨過鋸齒。"""
    anchor = path[index]
    remaining = len(path) - 1 - index
    if remaining < 6:
        pid.reset()
        return Plan("LINE END - HOVER", path=path, anchor=anchor)
    offset = np.linalg.norm(anchor - center)
    if offset > LOOKAHEAD:
        # 從 ID 2 接上短直線或偏離太多時，先到達最近點。
        pid.reset()
        return Plan("CENTER", steer(anchor - center, SLOW_RC), path, anchor, anchor)

    ahead = min(3 * LOOKAHEAD, remaining)
    bend = np.linalg.norm(path[index + ahead] - anchor) < 0.93 * ahead
    reach = LOOKAHEAD // 2 if bend or near_fork else LOOKAHEAD
    target = path[index + min(reach, remaining)]
    chord = np.linalg.norm(target - anchor)
    if chord < 2:
        pid.reset()
        return Plan("UNCLEAR TURN - HOVER", path=path, anchor=anchor)
    tangent = (target - anchor) / chord
    normal = np.array([-tangent[1], tangent[0]])
    error = float(np.dot(anchor - center, normal))
    correction = pid.update(error, normal, time.monotonic())
    slow = bend or near_fork or offset > LOOKAHEAD / 2 or remaining < 2 * LOOKAHEAD
    speed = SLOW_RC if slow else CRUISE_RC
    # 接近折返的尖角，前視弦很短時同時降低沿線速度。
    velocity = min(speed, 0.8 * chord) * tangent + correction * normal
    velocity *= min(1.0, CRUISE_RC / max(1.0, np.linalg.norm(velocity)))
    rc = (int(round(velocity[0])), 0, int(round(-velocity[1])), 0)
    return Plan("TRACE SLOW" if slow else "TRACE", rc, path, anchor, target,
                cross_error=error, correction=correction)


class Follower:
    """只記錄局部線形、眼前岔點和標記確認，不記錄目前是第幾條邊。"""

    def __init__(self):
        self.previous = None
        self.pid = CrossTrackPID()
        self.pending_fork = None
        self.locked_fork = None
        self.docking = False
        self.done = False
        self.interrupt()

    def interrupt(self):
        self.start_hits = self.end_hits = self.center_hits = 0
        # 暫停、失線時保留眼前待確認的岔口，重取連續新影格後才通過。
        self.fork_hits = 0
        self.pid.reset()

    def check_fork(self, track, index):
        """回傳是否允許推進、狀態文字、岔點位置。以線上距離解除鎖定。"""
        path = track.points
        if self.locked_fork is not None:
            # 不能只因岔路突然漏檢，就改追畫面中那條看似較直的膠帶。
            matches = [(i, name) for i, name in track.forks if name == self.locked_fork]
            if not matches:
                return False, "FORK LOST - HOVER", None
            i, name = min(matches, key=lambda pair: abs(pair[0] - index))
            if i - index > FORK_DISTANCE + MAX_SHIFT:
                return False, "FORK SHIFT - HOVER", path[i]
            if index - i <= LOOKAHEAD:
                return True, name, path[i]
            self.locked_fork = None

        if track.blocked_end and len(path) - 1 - index <= FORK_DISTANCE:
            self.fork_hits = 0
            return False, "UNKNOWN FORK - HOVER", path[-1]
        if track.blocked_start and index <= LOOKAHEAD:
            self.fork_hits = 0
            return False, "UNKNOWN FORK - HOVER", path[0]

        for i, name in track.forks:
            limit = FORK_DISTANCE + (MAX_SHIFT if self.pending_fork == name else 0)
            if -LOOKAHEAD <= i - index <= limit:
                if name != self.pending_fork:
                    self.pending_fork, self.fork_hits = name, 0
                self.fork_hits += 1
                if self.fork_hits < FORK_FRAMES:
                    return False, f"CHECK {name} {self.fork_hits}/{FORK_FRAMES}", path[i]
                self.locked_fork = name
                self.pending_fork, self.fork_hits = None, 0
                return True, name, path[i]
        if self.pending_fork is not None:
            self.fork_hits = 0
            return False, "RECHECK FORK - HOVER", None
        return True, "", None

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
            track = entry_path(centerlines(mask), start)
            if track is None:
                self.start_hits = 0
                return Plan("NO LINE ABOVE ID2 - HOVER")
            self.start_hits += 1
            if self.start_hits < CONFIRM_FRAMES:
                return Plan("HOLD ID2", path=track.points)
            index = 0
        else:
            match = match_path(centerlines(mask), self.previous, center)
            if match is None:
                self.interrupt()
                return Plan("LOST LINE - HOVER")
            track, index = match

        path = track.points
        allowed, label, joint = self.check_fork(track, index)
        if not allowed:
            self.pid.reset()
            self.end_hits = 0
            return Plan(label, path=path, anchor=path[index], junction=joint)
        self.previous = signature(path, index)
        if (not track.blocked_end and not any(i >= index for i, _ in track.forks)
                and at_finish(path, index, finish)):
            self.pid.reset()
            self.end_hits += 1
            self.docking = self.end_hits >= CONFIRM_FRAMES
            return Plan("ID4 CONFIRMED" if self.docking else "CHECK ID4",
                        path=path, anchor=path[index])
        self.end_hits = 0
        plan = follow(path, index, center, self.pid, joint is not None)
        if joint is not None:
            plan.status = f"{label} | {plan.status}"
            plan.junction = joint
        return plan


MANUAL = {
    ord("a"): (-18, 0, 0, 0), ord("d"): (18, 0, 0, 0),
    ord("w"): (0, 14, 0, 0), ord("s"): (0, -14, 0, 0),
    ord("x"): (0, 0, 18, 0), ord("z"): (0, 0, -18, 0),
    ord("c"): (0, 0, 0, 18), ord("v"): (0, 0, 0, -18),
}
WINDOW = "Lab11 v2 - Wall Trace"


def display(rgb, mask, markers, mode, plan, rc, gains):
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
    if plan.junction is not None:
        cv2.circle(view, pixel(plan.junction), 16, (0, 220, 255), 3)
    if plan.anchor is not None:
        cv2.circle(view, pixel(plan.anchor), 5, (255, 255, 255), -1)
    if plan.target is not None:
        cv2.circle(view, pixel(plan.target), 7, (255, 0, 255), 2)
    cv2.drawMarker(view, center, (0, 145, 255), cv2.MARKER_CROSS, 24, 2)
    lr, fb, ud, yaw = rc
    if lr or ud:
        tip = (center[0] + 5 * lr, center[1] - 5 * ud)
        cv2.arrowedLine(view, center, tip, (255, 215, 0), 3, tipLength=0.25)
    cv2.rectangle(view, (0, 0), (w, 86), (20, 20, 20), -1)
    kp, ki, kd = gains
    for y, text in [(23, f"{mode} | {plan.status}"),
                    (49, f"LR {lr:+d}   FB {fb:+d}   UD {ud:+d}   YAW {yaw:+d}"),
                    (75, f"PID {kp:.2f} / {ki:.2f} / {kd:.3f}    "
                         f"Cross {plan.cross_error:+.1f}px   Correction {plan.correction:+.1f}")]:
        cv2.putText(view, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 2)
    cv2.imshow(WINDOW, view)
    cv2.imshow("Mask", mask)


def control_loop(drone, worker):
    reader = drone.get_frame_read()
    cv2.namedWindow(WINDOW)
    cv2.namedWindow("Mask")
    cv2.createTrackbar("Black", "Mask", BLACK_THRESH, 255, lambda _: None)
    cv2.createTrackbar("Kp x100", "Mask", round(100 * LINE_KP), 150, lambda _: None)
    cv2.createTrackbar("Ki x100", "Mask", round(100 * LINE_KI), 50, lambda _: None)
    cv2.createTrackbar("Kd x1000", "Mask", round(1000 * LINE_KD), 200, lambda _: None)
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
        gains = (cv2.getTrackbarPos("Kp x100", "Mask") / 100,
                 cv2.getTrackbarPos("Ki x100", "Mask") / 100,
                 cv2.getTrackbarPos("Kd x1000", "Mask") / 1000)
        if gains != follower.pid.gains:
            follower.pid.gains = gains
            follower.pid.reset()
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

        if time.monotonic() - last_frame >= FRAME_TIMEOUT and (flying or preview):
            follower.interrupt()
            if plan.land:
                follower.done = False
            plan = Plan("FRAME TIMEOUT - HOVER")
        rc = plan.rc
        if flying:
            if plan.land:
                print("已對準 ID 4，降落。")
                return
            if not paused and rc != HOVER:
                yaw_error = (wall_yaw - drone.get_yaw() + 180) % 360 - 180
                rc = (*rc[:3], int(np.clip(yaw_error, -12, 12)))
            drone.send_rc_control(*rc)
        display(rgb, mask, markers, mode, plan, rc, gains)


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
