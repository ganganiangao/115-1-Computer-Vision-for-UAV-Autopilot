"""Lab11 v3。從右下 ID 2 循線到左端 ID 4，以膠帶寬度估計相對離牆距離。

在 uav 環境執行 python lab11/lab11_v3.py。起飛前先正對牆，選好安全的起始距離。
1 起飛、2 或 Esc 降落退出、3 暫停／繼續、t 地面預覽、r 回到等待 ID 2 並重新校準。
f 開關自動前後修正。若未在 ID 2 校準就離開起點，需回到起點按 r 重新校準。
w/s 前後、a/d 左右、x/z 升降、c/v 偏航，手動介入後按 3 恢復自動。
5 查高度、6 查電量。預覽只顯示計畫值，不送飛行指令。
需與 lab11_camera.py、calibration_result.xml 放在同一資料夾。影像會先去畸變再辨識。

Distance 是目前距離／起點距離的估計比值，假設同一平面、膠帶等寬、鏡頭正對牆。
青色短線標出量寬位置。只在可信直線修正，急彎、岔口、失線和對碼時自動 FB 歸零。
此估計沒有絕對距離或避障能力。距離異常暫停時，先檢查淨空及影像，再手動接管。
綠線為選定路徑，黃圈為分岔點，白點為線上最近點，紫點為前視目標。
藍框標出從 Mask 排除的固定紙張膠帶。起點必須在 ID 2 上方有向上的線頭。
Mask 顯示二值化後的膠帶。Black 為 0 時用 Otsu 自動選門檻，其他值為手動門檻。
Kp、Ki 的滑桿讀值除以 100，Kd 除以 1000。預設先用 PD，調參時看主畫面數值。
只有三岔點會比對出口方向；普通彎道和鋸齒線依當下中心線追蹤，不計轉彎次數。
"""

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import permutations
import logging
import time
from typing import Optional

import cv2
import numpy as np

if __package__:
    from .lab11_camera import WallCamera
else:
    from lab11_camera import WallCamera


START_ID, FINISH_ID = 2, 4
ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)  # 依現場印的碼調整
BLACK_THRESH = 0             # 0 = 自動，手動時請看 Mask 讓膠帶連續且背景為黑
MOUNT_REACH = 1.30           # 從碼中心往上、下找紙邊膠帶的最遠距離，單位為碼邊長
MOUNT_MIN_WIDTH = 0.35       # 短橫膠帶的最小長度，單位同上
MOUNT_MAX_WIDTH = 1.80       # 避免把長賽道整段遮掉
WORK_HEIGHT = 288            # 以下像素距離都以縮圖計，960x720 -> 384x288
LOOKAHEAD = 20               # 沿中心線量距離，不跨過兩邊的空白找黑點
MATCH_OFFSETS = np.array([-54, -30, -14, 0, 14, 30, 54])
MAX_SHIFT = 25               # 兩幀間允許的線形位移
MAX_OFFSET = 54              # 超過此距離不追附近另一條線
CRUISE_RC, SLOW_RC = 14, 7
LINE_KP, LINE_KI, LINE_KD = 0.48, 0.0, 0.035   # 以縮圖 px 和秒計，現場再調
CORRECTION_LIMIT = 11       # 線法向的最大 RC

# 前後軸使用百分點誤差。例：估計距離是起點的 1.15 倍，誤差為 +15，應向前。
FB_KP, FB_KI, FB_KD = 0.28, 0.0, 0.012
FB_FORWARD_MAX, FB_BACK_MAX = 5, 8     # 靠牆方向的指令上限較低
WIDTH_CAL_FRAMES = 8                  # ID 2 對齊後連續量測，飛行途中不改基準
WIDTH_CONFIRM_FRAMES = 4              # 距離連續偏向同一側才修正
DISTANCE_DEADBAND = 0.10              # 起始距離 ±10% 內不動前後軸
DISTANCE_MIN, DISTANCE_MAX = 0.70, 1.50  # 超出可信範圍先停，持續異常則暫停
FB_MAX_SECONDS = 1.2                  # 單次持續修正的上限，超時轉人工確認
FB_YAW_LIMIT = 10                     # 偏離起始航向太多時不做前後修正（度）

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
    tape_boxes: tuple = ()      # 工作縮圖座標，只記錄本幀實際辨識出的固定膠帶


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
    straight: bool = False


@dataclass
class Track:
    points: np.ndarray
    forks: list                 # (路徑索引, 出口名稱)
    blocked_start: bool = False
    blocked_end: bool = False


def mounting_tape(mask, corners):
    """碼本身已遮掉。將紙面轉正後，只找碼上、下方橫跨中線的短膠帶。"""
    # 以碼的影像位置決定上方，避免 ArUco 圖案旋轉 90° 時誤遮左右兩側。
    corners = np.roll(corners, -int(corners.sum(axis=1).argmin()), axis=0)
    side = 64
    cx, cy = 2 * side, int((MOUNT_REACH + 0.35) * side)
    square = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (side / 2)
    square += (cx, cy)
    to_image = cv2.getPerspectiveTransform(square, corners.astype(np.float32))
    patch = cv2.warpPerspective(mask, to_image, (2 * cx, 2 * cy),
                                flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    # 水平方向開運算使 T 字的直線部分脫離橫條，原始 Mask 的直線仍保留。
    width = max(3, round(side * MOUNT_MIN_WIDTH) | 1)
    bars = cv2.morphologyEx(patch, cv2.MORPH_OPEN, np.ones((1, width), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(bars)
    nearest = {}
    for x, y, w, h, area in stats[1:]:
        dy = y + h / 2 - cy
        if not 0.5 * side <= abs(dy) <= MOUNT_REACH * side:
            continue
        # 固定膠帶應該在碼中心的兩側都看得見。起點上方真正的 L 彎只往左延伸。
        if x > cx - 0.13 * side or x + w < cx + 0.13 * side:
            continue
        if w > MOUNT_MAX_WIDTH * side or h > 0.32 * side or w < 2 * h or area < 0.5 * w * h:
            continue
        above = dy < 0
        if above not in nearest or abs(dy) < nearest[above][0]:
            # 左右多留一些，清除膠帶末端；上下只多遮一小圈，保留短起跑線。
            left, right = x - 4, x + w + 3
            top, bottom = y - 1, y + h
            box = np.float32([[left, top], [right, top], [right, bottom], [left, bottom]])
            quad = cv2.perspectiveTransform(box[None], to_image)[0]
            nearest[above] = (abs(dy), np.rint(quad).astype(np.int32))
    return tuple(quad for _, quad in nearest.values())


def read_wall(rgb, threshold=BLACK_THRESH):
    """先在原圖讀碼，再從循線遮罩排除 ArUco 黑框與固定紙張的短橫膠帶。"""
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
            padded = center + 1.14 * (points - center)
            cv2.fillConvexPoly(mask, np.rint(padded * scale).astype(np.int32), 0)
            marker = Marker(center * scale, float(side * scale))
            markers[int(number)] = marker
            if number in (START_ID, FINISH_ID) and marker.size >= 12:
                marker.tape_boxes = mounting_tape(mask, points * scale)
                for box in marker.tape_boxes:
                    cv2.fillConvexPoly(mask, box, 0)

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
    """只接受 ID 2 上方、以垂直上升為主的線頭，不追橫膠帶或從岔點起步。"""
    best, distance = None, float("inf")
    for track in tracks:
        path = track.points
        dx, dy = path[0] - marker.center
        gap = -dy - marker.size / 2
        if track.blocked_start or abs(dx) > 0.35 * marker.size or gap < 0:
            continue
        if -dy > (MOUNT_REACH + 0.15) * marker.size:
            continue
        # 只檢查起頭一小段，避免把接下來向左的直角算入起步方向。
        probe = int(np.clip(round(marker.size * 0.16), 6, 12))
        drift, down = path[min(probe, len(path) - 1)] - path[0]
        rise = -down
        if rise < 0.75 * probe or abs(drift) > 0.60 * rise:
            continue
        if np.hypot(dx, gap) < distance:
            best, distance = track, np.hypot(dx, gap)
    return best


def signature(path, index):
    return path[np.clip(index + MATCH_OFFSETS, 0, len(path)-1)]


def match_path(tracks, previous, center, start=None):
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
        # 只有確定仍是 ID 2 正上方的起跑線，才為紙張留白放寬線頭距離。
        at_entry = idx == 0 and start is not None and entry_path((track,), start) is not None
        if distances.min() <= MAX_OFFSET or (idx == 0 and distances.min() <= 80) or at_entry:
            best, best_cost = (track, idx), cost[j]
    return best


def at_finish(path, index, marker):
    """只接受 ID 4 在前方線尾左側，且已沿最後一段向左接近線尾的情形。"""
    if marker is None or len(path) - 1 - index > 2 * LOOKAHEAD:
        return False
    dx, dy = path[-1] - marker.center
    if not 0.42 * marker.size <= dx <= 1.35 * marker.size or abs(dy) > 0.32 * marker.size:
        return False
    # 包含錨點後方少許線段，以便即將抵達線尾時仍可判定方向。
    tail = path[max(0, index - 12):]
    return (tail[0, 0] - tail[-1, 0] > 0.88 * (len(tail) - 1)
            and np.ptp(tail[:, 1]) < max(10, 0.25 * len(tail)))


def steer(delta, limit):
    """對碼和回線只用 LR/UD。影像向下為正，Tello 升降向上為正。"""
    length = np.linalg.norm(delta)
    velocity = delta * min(0.75, limit / max(1, length))
    return (int(round(velocity[0])), 0, int(round(-velocity[1])), 0)


class FilteredPID:
    """循線與前後軸各用一個實例，分開記錄積分、濾波後的導數與輸出上下限。"""

    def __init__(self, gains, lower, upper):
        self.gains = gains
        self.lower, self.upper = lower, upper
        self.reset()

    def reset(self):
        self.last_time = None
        self.last_normal = None
        self.last_error = self.integral = self.rate = 0.0

    def update(self, error, now, normal=None):
        kp, ki, kd = self.gains
        if self.last_time is not None:
            dt = now - self.last_time
            # 大角度轉向後，前一條線的誤差和新線不再是同一個方向。
            turned = normal is not None and np.dot(self.last_normal, normal) < 0.75
            if not 0 < dt < FRAME_TIMEOUT or turned:
                self.reset()
            else:
                rate = (error - self.last_error) / max(dt, 0.01)
                self.rate += dt / (0.10 + dt) * (rate - self.rate)
                if ki > 0:
                    candidate = np.clip(self.integral + error * dt, -40, 40)
                    output = kp * error + ki * candidate + kd * self.rate
                    if self.lower <= output <= self.upper or output * error < 0:
                        self.integral = candidate
        self.last_time, self.last_error, self.last_normal = now, error, normal
        output = kp * error + ki * self.integral + kd * self.rate
        return float(np.clip(output, self.lower, self.upper))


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
    correction = pid.update(error, time.monotonic(), normal)
    slow = bend or near_fork or offset > LOOKAHEAD / 2 or remaining < 2 * LOOKAHEAD
    speed = SLOW_RC if slow else CRUISE_RC
    # 接近折返的尖角，前視弦很短時同時降低沿線速度。
    velocity = min(speed, 0.8 * chord) * tangent + correction * normal
    velocity *= min(1.0, CRUISE_RC / max(1.0, np.linalg.norm(velocity)))
    rc = (int(round(velocity[0])), 0, int(round(-velocity[1])), 0)
    return Plan("TRACE SLOW" if slow else "TRACE", rc, path, anchor, target,
                cross_error=error, correction=correction, straight=not slow)


def measure_tape(mask, track, index, calibrating=False):
    """沿選定中心線取多個法向剖面，量出每個剖面穿過的連續白帶寬度。"""
    path = track.points
    span = 12
    # 起點短直線可能不夠長，可採用連通路徑上第一個轉角後的直線樣本。
    lo, hi = (span, 140) if calibrating else (index - 26, index + 26)
    ids = np.arange(max(span, lo), min(len(path) - span, hi + 1), 4)
    if not len(ids):
        return None, ()

    def straight_at(i):
        # 單位弧長取樣，局部弦長明顯變短代表轉彎。
        return np.linalg.norm(path[i + span] - path[i - span], axis=-1) >= 1.97 * span

    if not calibrating and (index < span or index + span >= len(path) or not straight_at(index)):
        return None, ()
    ids = ids[straight_at(ids)]
    for fork, _ in track.forks:
        ids = ids[np.abs(ids - fork) > FORK_DISTANCE]
    if track.blocked_start:
        ids = ids[ids > FORK_DISTANCE]
    if track.blocked_end:
        ids = ids[len(path) - 1 - ids > FORK_DISTANCE]
    if len(ids) < 5:
        return None, ()

    tangents = path[ids + span] - path[ids - span]
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    # 每半像素取樣一次。只計算中心到兩側首個穩定背景，不把隔壁的線算進去。
    offsets = np.arange(-36, 36.1, 0.5)
    xy = path[ids, None, :] + offsets[None, :, None] * normals[:, None, :]
    profiles = cv2.remap(mask, xy.astype(np.float32), None, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    mid = len(offsets) // 2

    def first_edge(side):
        # 找到連續背景後，在前一個樣本和背景之間內插半亮度位置。
        # 可減少同一條帶從水平轉為斜向時，邊緣取整造成的假寬度變化。
        bg = side < 128
        edge = np.argmax(bg[:, :-2] & bg[:, 1:-1] & bg[:, 2:], axis=1)
        rows = np.arange(len(edge))
        inner = side[rows, np.maximum(0, edge - 1)].astype(float)
        outer = side[rows, edge].astype(float)
        fraction = np.clip((inner - 127.5) / np.maximum(1.0, inner - outer), 0, 1)
        return np.where(edge > 0, 0.5 * (edge - 1 + fraction), 0.0)

    left = first_edge(profiles[:, mid::-1])
    right = first_edge(profiles[:, mid:])
    widths = left + right
    good = ((profiles[:, mid] >= 128) & (left > 0) & (right > 0) & (widths >= 3.5)
            & (np.abs(left - right) <= np.maximum(2.0, widths * 0.30)))
    if np.count_nonzero(good) < 5:
        return None, ()
    median = float(np.median(widths[good]))
    good &= np.abs(widths - median) <= max(1.0, median * 0.14)
    if np.count_nonzero(good) < max(5, 0.65 * len(ids)):
        return None, ()
    anchors = path[ids[good]]
    bars = np.stack((anchors - left[good, None] * normals[good],
                     anchors + right[good, None] * normals[good]), axis=1)
    return float(np.median(widths[good])), bars


class WallDistance:
    """用等寬膠帶的影像尺度估計相對距離，基準只在 ID 2 取得一次。"""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.reference = None
        self.pid = FilteredPID((FB_KP, FB_KI, FB_KD), -FB_BACK_MAX, FB_FORWARD_MAX)
        self.samples = deque(maxlen=max(WIDTH_CAL_FRAMES, WIDTH_CONFIRM_FRAMES))
        self.suspend()

    def suspend(self, reason="IDLE"):
        """不沿用舊速度、連續幀數或積分，保留本次起飛的校準結果。"""
        self.samples.clear()
        self.width, self.bars = None, ()
        self.status = reason if self.enabled else "OFF"
        self.started = self.last_sample = None
        self.pid.reset()

    def sample(self, mask, track, index, now, calibrating=False):
        if self.last_sample is not None and now - self.last_sample >= FRAME_TIMEOUT:
            self.suspend()
        self.width, self.bars = measure_tape(mask, track, index, calibrating)
        if self.width is None:
            self.suspend("NO RELIABLE WIDTH")
            return False
        self.last_sample = now
        return True

    def calibrate(self, mask, track, now):
        if not self.enabled or self.reference is not None:
            return True
        if not self.sample(mask, track, 0, now, calibrating=True):
            return False
        if not 5 <= self.width <= 35:
            self.suspend("CHECK TAPE / MASK")
            return False
        self.samples.append(self.width)
        self.status = f"CAL {len(self.samples)}/{WIDTH_CAL_FRAMES}"
        if len(self.samples) < WIDTH_CAL_FRAMES:
            return False
        value = float(np.median(self.samples))
        if np.ptp(self.samples) > max(1.0, 0.12 * value):
            self.status = "CAL UNSTABLE"
            return False
        self.reference = value
        self.suspend("CAL OK")
        return True

    def command(self, width, now):
        """回傳 (FB, 是否立即懸停, 是否暫停等人工確認)。正 FB 靠牆，負 FB 遠離。"""
        if (not self.enabled or self.reference is None or width is None
                or not np.isfinite(width) or width <= 0):
            self.suspend("NO RELIABLE WIDTH")
            return 0, False, False
        ratio = self.reference / width
        # 細線的量化誤差大，至少容許約一個像素的差距。
        tolerance = max(DISTANCE_DEADBAND, 1.0 / max(1.0, self.reference - 1))
        self.samples.append(ratio)
        recent = list(self.samples)[-WIDTH_CONFIRM_FRAMES:]
        enough = len(recent) == WIDTH_CONFIRM_FRAMES
        if not DISTANCE_MIN <= ratio <= DISTANCE_MAX:
            self.pid.reset()
            self.started = None
            self.status = "TOO CLOSE" if ratio < DISTANCE_MIN else "TOO FAR"
            alarm = enough and (max(recent) < DISTANCE_MIN or min(recent) > DISTANCE_MAX)
            return 0, True, alarm

        far = min(recent) > 1 + tolerance
        near = max(recent) < 1 - tolerance
        if (not enough or not (far or near) or max(recent) - min(recent) > 0.12
                or min(recent) < DISTANCE_MIN or max(recent) > DISTANCE_MAX):
            self.pid.reset()
            self.started = None
            self.status = "OK" if abs(ratio - 1) <= tolerance else "CONFIRM"
            return 0, False, False

        if self.started is None:
            self.started = now
        if now - self.started >= FB_MAX_SECONDS:
            self.status = "FB TIMEOUT"
            return 0, True, True
        error = (float(np.median(recent)) - 1) * 100
        fb = int(round(self.pid.update(error, now)))
        self.status = "FAR" if far else "NEAR"
        # 即使導數瞬間過大，也不允許把修正方向反過來。
        return (max(0, fb) if far else min(0, fb)), False, False


class Follower:
    """只記錄局部線形、眼前岔點和標記確認，不記錄目前是第幾條邊。"""

    def __init__(self, wall_enabled=True):
        self.previous = None
        self.pid = FilteredPID((LINE_KP, LINE_KI, LINE_KD), -CORRECTION_LIMIT, CORRECTION_LIMIT)
        self.wall = WallDistance(wall_enabled)
        self.wall_alarm = False
        self.pending_fork = None
        self.locked_fork = None
        self.docking = False
        self.done = False
        self.interrupt()

    def interrupt(self):
        self.start_hits = self.end_hits = self.center_hits = 0
        self.wall.suspend()
        self.wall_alarm = False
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

    def update(self, mask, markers, yaw_error=0):
        """每張新影格呼叫一次。掉線時保留上次線形，但不沿用速度。"""
        center = np.array([mask.shape[1] / 2, mask.shape[0] / 2])
        finish = markers.get(FINISH_ID)
        if self.wall_alarm:
            return Plan("WALL ALERT - 3 TO RESUME")
        if self.done:
            return Plan("DONE")
        if self.docking:
            self.wall.suspend("ID4")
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
                self.interrupt()
                return Plan("WAIT ID2")
            delta = start.center - center
            if np.linalg.norm(delta) > MARKER_TOL:
                self.interrupt()
                return Plan("ALIGN ID2", steer(delta, ALIGN_RC), target=start.center)
            track = entry_path(centerlines(mask), start)
            if track is None:
                self.interrupt()
                return Plan("NO LINE ABOVE ID2 - HOVER")
            self.start_hits += 1
            if not self.wall.calibrate(mask, track, time.monotonic()):
                return Plan("HOLD ID2 - CALIBRATING", path=track.points)
            if self.start_hits < CONFIRM_FRAMES:
                return Plan("HOLD ID2", path=track.points)
            index = 0
        else:
            match = match_path(centerlines(mask), self.previous, center, markers.get(START_ID))
            if match is None:
                self.interrupt()
                return Plan("LOST LINE - HOVER")
            track, index = match

        path = track.points
        allowed, label, joint = self.check_fork(track, index)
        if not allowed:
            self.pid.reset()
            self.wall.suspend("FORK")
            self.end_hits = 0
            return Plan(label, path=path, anchor=path[index], junction=joint)
        self.previous = signature(path, index)
        if (not track.blocked_end and not any(i >= index for i, _ in track.forks)
                and at_finish(path, index, finish)):
            self.pid.reset()
            self.wall.suspend("ID4")
            self.end_hits += 1
            self.docking = self.end_hits >= CONFIRM_FRAMES
            return Plan("ID4 CONFIRMED" if self.docking else "CHECK ID4",
                        path=path, anchor=path[index])
        self.end_hits = 0
        plan = follow(path, index, center, self.pid, joint is not None)
        if joint is not None:
            plan.status = f"{label} | {plan.status}"
            plan.junction = joint

        # 前後軸只能疊加在已確認的穩定直線上。切勿覆蓋失線、對碼、懸停或手動指令。
        wall = self.wall
        now = time.monotonic()
        if not wall.enabled or wall.reference is None:
            wall.suspend("NO REF")
        elif not plan.straight or any(abs(i - index) <= FORK_DISTANCE for i, _ in track.forks):
            wall.suspend("FB HOLD")
        elif abs(yaw_error) > FB_YAW_LIMIT:
            wall.suspend("YAW HOLD")
        elif wall.sample(mask, track, index, now):
            fb, stop, self.wall_alarm = wall.command(wall.width, now)
            if stop:
                self.pid.reset()
                plan.rc = HOVER
                plan.status = "WALL ALERT - 3 TO RESUME" if self.wall_alarm else "CHECK DISTANCE - HOVER"
            else:
                lr, _, ud, yaw = plan.rc
                plan.rc = (lr, fb, ud, yaw)
        return plan


MANUAL = {
    ord("a"): (-18, 0, 0, 0), ord("d"): (18, 0, 0, 0),
    ord("w"): (0, 14, 0, 0), ord("s"): (0, -14, 0, 0),
    ord("x"): (0, 0, 18, 0), ord("z"): (0, 0, -18, 0),
    ord("c"): (0, 0, 0, 18), ord("v"): (0, 0, 0, -18),
}
WINDOW = "Lab11 v3 - Wall Trace"


def display(rgb, mask, markers, mode, plan, rc, follower):
    view = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = view.shape[:2]
    scale = h / WORK_HEIGHT
    center = (w // 2, h // 2)

    def pixel(p):
        return tuple(np.rint(p * scale).astype(int))

    for number, marker in markers.items():
        for box in marker.tape_boxes:
            cv2.polylines(view, [np.rint(box * scale).astype(np.int32)],
                          True, (255, 95, 0), 2)
        cv2.putText(view, f"ID {number}", pixel(marker.center), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 215, 255), 2)
    wall = follower.wall
    if plan.path is not None:
        cv2.polylines(view, [np.rint(plan.path * scale).astype(np.int32)],
                      False, (25, 225, 55), 3)
        for a, b in wall.bars:
            cv2.line(view, pixel(a), pixel(b), (255, 255, 0), 1, cv2.LINE_AA)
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
    kp, ki, kd = follower.pid.gains
    for y, text in [(23, f"{mode} | {plan.status}"),
                    (49, f"LR {lr:+d}   FB {fb:+d}   UD {ud:+d}   YAW {yaw:+d}"),
                    (75, f"PID {kp:.2f} / {ki:.2f} / {kd:.3f}    "
                         f"Cross {plan.cross_error:+.1f}px   Correction {plan.correction:+.1f}")]:
        cv2.putText(view, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 2)

    ref = "--" if wall.reference is None else f"{wall.reference:.1f}"
    width = "--" if wall.width is None else f"{wall.width:.1f}"
    ratio = "--" if wall.width is None or wall.reference is None else f"{wall.reference / wall.width:.2f}x"
    kp, ki, kd = wall.pid.gains
    color = (50, 75, 255) if follower.wall_alarm else (0, 220, 255)
    cv2.rectangle(view, (0, h - 60), (w, h), (20, 20, 20), -1)
    for y, text in [(h - 36, f"Wall {wall.status}   Width {width}px   Ref {ref}px   Distance {ratio}"),
                    (h - 10, f"FB PID {kp:.2f} / {ki:.2f} / {kd:.3f}    [F] Auto FB "
                             f"{'ON' if wall.enabled else 'OFF'}")]:
        cv2.putText(view, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.60, color, 2)
    cv2.imshow(WINDOW, view)
    cv2.imshow("Mask", mask)


def control_loop(drone, worker):
    camera = WallCamera()
    reader = drone.get_frame_read()
    cv2.namedWindow(WINDOW)
    cv2.namedWindow("Mask")
    cv2.createTrackbar("Black", "Mask", BLACK_THRESH, 255, lambda _: None)
    cv2.createTrackbar("Kp x100", "Mask", round(100 * LINE_KP), 150, lambda _: None)
    cv2.createTrackbar("Ki x100", "Mask", round(100 * LINE_KI), 50, lambda _: None)
    cv2.createTrackbar("Kd x1000", "Mask", round(1000 * LINE_KD), 200, lambda _: None)
    cv2.createTrackbar("FB Kp x100", "Mask", round(100 * FB_KP), 100, lambda _: None)
    cv2.createTrackbar("FB Ki x100", "Mask", round(100 * FB_KI), 30, lambda _: None)
    cv2.createTrackbar("FB Kd x1000", "Mask", round(1000 * FB_KD), 100, lambda _: None)
    print("[1] 起飛  [t] 地面預覽  [3] 暫停/繼續  [f] 自動前後  [r] 重找 ID2  [2/Esc] 降落退出")
    print("請正對牆面並自行確認起始距離。Distance 只表示相對於 ID 2 的估計倍數。")
    follower = Follower()
    threshold = BLACK_THRESH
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
                follower, paused = Follower(follower.wall.enabled), False
                takeoff = worker.submit(drone.takeoff)
            else:
                print("尚無即時影像，無法起飛。")
        elif key == ord("t") and not flying and takeoff is None:
            preview, paused, follower = not preview, False, Follower(follower.wall.enabled)
        elif key == ord("f") and takeoff is None:
            wall = follower.wall
            if not wall.enabled and wall.reference is None and follower.previous is not None:
                print("缺少起始線寬。回到 ID 2 按 r，再按 f 啟用自動前後修正。")
            else:
                wall.enabled = not wall.enabled
                wall.suspend()
                print("自動前後修正", "開啟" if wall.enabled else "關閉")
                if flying:
                    drone.send_rc_control(*HOVER)
        elif key == ord("3") and (flying or preview):
            paused, manual_until = not paused, 0.0
            follower.interrupt()
            if flying:
                drone.send_rc_control(*HOVER)
                wall_yaw = drone.get_yaw()
        elif key == ord("r") and (flying or preview):
            follower, manual_until = Follower(follower.wall.enabled), 0.0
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
        # 用原始影格判斷是否停更，僅對新幀去畸變。辨識與顯示共用同一張校正圖。
        rgb = camera.undistort(rgb)
        new_threshold = cv2.getTrackbarPos("Black", "Mask")
        if new_threshold != threshold:
            # 切換門檻會改變膠帶的像素寬度，不能把門檻變化當成距離變化。
            threshold = new_threshold
            if follower.wall.reference is not None and follower.previous is not None:
                follower.wall.enabled = False
                print("黑線門檻已改變，關閉自動前後修正。回到 ID 2 按 r、f 可重新校準。")
            follower.wall.reference = None
            follower.wall.suspend()
        mask, markers = read_wall(rgb, threshold)
        gains = (cv2.getTrackbarPos("Kp x100", "Mask") / 100,
                 cv2.getTrackbarPos("Ki x100", "Mask") / 100,
                 cv2.getTrackbarPos("Kd x1000", "Mask") / 1000)
        if gains != follower.pid.gains:
            follower.pid.gains = gains
            follower.pid.reset()
        fb_gains = (cv2.getTrackbarPos("FB Kp x100", "Mask") / 100,
                    cv2.getTrackbarPos("FB Ki x100", "Mask") / 100,
                    cv2.getTrackbarPos("FB Kd x1000", "Mask") / 1000)
        if fb_gains != follower.wall.pid.gains:
            follower.wall.pid.gains = fb_gains
            follower.wall.suspend()
        mode = "PREVIEW" if preview else ("FLY" if flying else "GROUND")
        yaw_error = (wall_yaw - drone.get_yaw() + 180) % 360 - 180 if flying else 0
        if takeoff is not None:
            plan = Plan("TAKING OFF")
        elif not flying and not preview:
            plan = Plan("1: TAKEOFF   T: PREVIEW")
        elif paused:
            reason = "WALL ALERT" if follower.wall_alarm else "PAUSED"
            plan = Plan("MANUAL", manual_rc) if now < manual_until else Plan(f"{reason} - 3 TO RESUME")
        else:
            plan = follower.update(mask, markers, yaw_error)
            if follower.wall_alarm:
                paused = True
                manual_until = 0.0
                print(f"[{follower.wall.status}] 已暫停，請確認離牆距離與黑線，按 3 繼續。")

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
                rc = (*rc[:3], int(np.clip(yaw_error, -12, 12)))
            drone.send_rc_control(*rc)
        display(rgb, mask, markers, mode, plan, rc, follower)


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
